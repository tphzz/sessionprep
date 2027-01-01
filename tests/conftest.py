import json
import os
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest

try:
    from ptsl import PTSL_pb2 as pt
except ImportError:
    pt = None


def pytest_addoption(parser):
    parser.addoption(
        "--ptsl-live", action="store_true",
        help="Run tests that create disposable sessions in a running Pro Tools host",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "ptsl_live: mark test to require a live Pro Tools connection")
    if (
        sys.platform.startswith("linux")
        and not os.environ.get("DISPLAY")
        and not os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _reset_template_audit_cache():
    """Keep tests isolated from cached DAW template audit snapshots."""
    from sessionpreplib.daw_processors.template_audit_cache import clear_template_audit_cache

    clear_template_audit_cache()
    yield
    clear_template_audit_cache()


def _dispose_leaked_qt_widgets(before_ptrs: set[int], destroyed_conns: list[object]) -> None:
    if "PySide6.QtWidgets" not in sys.modules:
        return
    import shiboken6
    from PySide6.QtCore import QEvent, QObject, QThread
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        for conn in destroyed_conns:
            QObject.disconnect(conn)
        return
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    for conn in destroyed_conns:
        QObject.disconnect(conn)
    if isinstance(app, QApplication):
        for widget in list(app.topLevelWidgets()):
            if not shiboken6.isValid(widget) or widget.parent() is not None:
                continue
            if int(shiboken6.getCppPointer(widget)[0]) in before_ptrs or widget.inherits("QTipLabel"):
                continue
            for thread in widget.findChildren(QThread):
                if shiboken6.isValid(thread) and thread.isRunning():
                    cancel = getattr(thread, "cancel", None)
                    cancel() if callable(cancel) else thread.requestInterruption()
                    thread.wait(5000)
            widget.hide()
            if shiboken6.isValid(widget):
                widget.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def _ensure_windows_offscreen_font(app) -> int:
    """Register Segoe UI once per worker when running Qt offscreen on Windows."""
    from PySide6.QtGui import QFont, QFontDatabase

    windows_directory = os.environ.get("WINDIR")
    if not windows_directory or app.platformName() != "offscreen" or QFontDatabase.families():
        return -1
    font_file = Path(windows_directory) / "Fonts" / "segoeui.ttf"
    if not font_file.is_file():
        return -1
    font_id = QFontDatabase.addApplicationFont(str(font_file))
    if font_id >= 0:
        app.setFont(QFont(QFontDatabase.applicationFontFamilies(font_id)[0], 9))
    return font_id


@pytest.fixture(autouse=True)
def _flush_qt_deferred_deletes():
    """Dispose leaked top-level Qt widgets and flush DeferredDelete events after each test."""
    before_ptrs: set[int] = set()
    destroyed_conns: list[object] = []
    if "PySide6.QtWidgets" in sys.modules:
        import shiboken6
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if isinstance(app, QApplication):
            _ensure_windows_offscreen_font(app)
            for widget in app.topLevelWidgets():
                if shiboken6.isValid(widget) and not widget.inherits("QTipLabel"):
                    ptr = int(shiboken6.getCppPointer(widget)[0])
                    before_ptrs.add(ptr)
                    destroyed_conns.append(
                        widget.destroyed.connect(lambda _o=None, p=ptr: before_ptrs.discard(p))
                    )
    try:
        yield
    finally:
        _dispose_leaked_qt_widgets(before_ptrs, destroyed_conns)


@pytest.fixture(scope="session")
def _font_app():
    """Keep the fallback face registered for the lifetime of headless Qt tests."""
    from PySide6.QtGui import QFontDatabase
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    original = app.font()
    font_id = _ensure_windows_offscreen_font(app)
    yield app
    if font_id >= 0:
        app.setFont(original)
        QFontDatabase.removeApplicationFont(font_id)


@pytest.fixture
def form_font(_font_app):
    """Restore the application's font after a geometry test changes its size."""
    from PySide6.QtGui import QFontDatabase, QFontInfo

    original = _font_app.font()
    if not QFontDatabase.families() or not QFontInfo(original).family():
        pytest.skip("Form geometry requires a resolved platform font")
    yield
    _font_app.setFont(original)


@pytest.fixture
def mock_engine():
    """Provides a MagicMock of a py-ptsl Engine.
    
    The raw_client.SendGrpcRequest method is mocked so test functions
    can assert what Request was sent, and configure what Response it
    should return.
    """
    engine = MagicMock()
    engine.client = MagicMock()
    engine.client.session_id = "test-session-123"
    engine.client.raw_client = MagicMock()
    
    # Default: returning an empty pt.Response just so it doesn't crash
    if pt:
        engine.client.raw_client.SendGrpcRequest.return_value = pt.Response(
            header=pt.ResponseHeader(status=pt.Completed),
            response_body_json="{}"
        )
    return engine

def make_ptsl_response(status, body_json="", error_json=""):
    """Helper to build a fake pt.Response protobuf."""
    if not pt:
        return None
        
    return pt.Response(
        header=pt.ResponseHeader(status=status),
        response_body_json=body_json,
        response_error_json=error_json
    )

@pytest.fixture
def ptsl_factory():
    """Factory fixture returning helper functions for creating protobuf responses."""
    
    class Factory:
        @staticmethod
        def ok(body_dict=None):
            if body_dict is None:
                body_dict = {}
            return make_ptsl_response(pt.Completed, json.dumps(body_dict))
            
        @staticmethod
        def fail(error_msg="Test error", error_type=pt.PT_UnknownError):
            # Pro Tools errors are usually a JSON serialized ResponseError protobuf
            from google.protobuf import json_format
            
            err = pt.ResponseError()
            e = err.errors.add()
            e.command_error_type = error_type
            e.command_error_message = error_msg
            
            err_json = json_format.MessageToJson(err, preserving_proto_field_name=True)
            return make_ptsl_response(pt.Failed, error_json=err_json)

    return Factory()
