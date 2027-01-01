from ..detector import TrackDetector
from ..models import DetectorResult, IssueLocation, Severity


class UltrasonicDetector(TrackDetector):
    id = "ultrasonic"
    name = "Ultrasonic Content"
    shorthand = "US"

    @classmethod
    def html_help(cls) -> str:
        return (
            "<b>Description</b><br/>"
            "Checks high-sample-rate tracks (50 kHz and above, such as 88.2 or 96 kHz) for "
            "sustained inaudible ultrasonic energy above 24.1 kHz on each channel. Triggers when "
            "at least 500 ms of continuous ultrasonic energy exceeds both \u221260 dBFS RMS and "
            "\u221235 dB relative to the track's musical program level."
            "<br/><br/>"
            "<b>Results</b><br/>"
            "<b>OK</b> \u2013 No sustained ultrasonic noise detected (or sample rate is below 50 kHz).<br/>"
            "<b>INFO</b> \u2013 Sustained ultrasonic energy found above 24.1 kHz."
            "<br/><br/>"
            "<b>Interpretation</b><br/>"
            "Converter noise shaping, switch-mode power supplies, and certain synths or mic preamps "
            "can leave loud inaudible energy above 24 kHz on 88.2/96 kHz stems. Even though you "
            "cannot hear it directly, feeding ultrasonic noise into nonlinear plugins (saturators, "
            "tape emulations, analog-modeled compressors) can fold harsh aliasing back into the "
            "audible range. Enable the Ultrasonic Filter repair in Phase 2 to clean it up, or leave "
            "untouched for sound-design stems meant to be pitched down heavily."
        )

    def analyze(self, track):
        if track.samplerate < 50000:
            return DetectorResult(self.id, Severity.CLEAN, "sample rate below 50 kHz",
                                  {"eligible": False, "regions": []}, applicable=False)
        from ..repairs import band_evidence

        evidence = band_evidence(
            track.audio_data, track.samplerate, low_hz=24100, high_hz=track.samplerate / 2,
            window_sec=0.1, level_db=-60, ratio_db=-35, consecutive=5,
        )
        issues = [
            IssueLocation(start, end, channel, Severity.INFO, self.id,
                          "Sustained ultrasonic energy", 24100, track.samplerate / 2)
            for start, end, channel in evidence["regions"]
        ]
        return DetectorResult(
            self.id, Severity.INFO if issues else Severity.CLEAN,
            "sustained ultrasonic content" if issues else "no sustained ultrasonic content",
            {"eligible": True, **evidence}, issues=issues,
            hint="review ultrasonic filtering" if issues else None,
        )
