"""Tests for MCP tool implementations."""

import os
import pytest

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "..", "reference_scripts", "sample_data")
SAMPLE_EASY = os.path.join(SAMPLE_DIR, "demo_recording.easy")


@pytest.fixture
def sample_easy_path():
    if not os.path.isfile(SAMPLE_EASY):
        pytest.skip("Sample .easy file not found")
    return SAMPLE_EASY


class TestFileInfo:
    def test_file_info(self, sample_easy_path):
        from ne_eeg_server.tools import file_info

        result = file_info(sample_easy_path)

        assert result["format"] == "easy"
        assert result["num_channels"] >= 8
        assert result["sampling_rate_hz"] == 500
        assert result["duration_s"] > 0
        assert result["file_size_bytes"] > 0
        assert len(result["channel_labels"]) == result["num_channels"]

    def test_file_info_missing(self):
        from ne_eeg_server.tools import file_info

        with pytest.raises(ValueError, match="File not found"):
            file_info("/nonexistent/file.easy")

    def test_file_info_unsupported_format(self, tmp_path):
        from ne_eeg_server.tools import file_info

        bad_file = tmp_path / "test.csv"
        bad_file.write_text("1,2,3")

        with pytest.raises(ValueError, match="Unsupported format"):
            file_info(str(bad_file))


class TestListEvents:
    def test_list_events(self, sample_easy_path):
        from ne_eeg_server.tools import list_events

        result = list_events(sample_easy_path)

        assert "num_events" in result
        assert isinstance(result["events"], list)
        assert result["total_duration_s"] > 0


class TestSignalQuality:
    def test_signal_quality(self, sample_easy_path):
        from ne_eeg_server.tools import signal_quality

        result = signal_quality(sample_easy_path)

        assert "qc_summary" in result
        assert result["qc_summary"]["channels_total"] > 0
        assert "per_channel" in result
        assert len(result["per_channel"]) > 0

        # Check each channel has expected fields
        for ch_label, ch_data in result["per_channel"].items():
            assert "pass" in ch_data
            assert "rms_raw_uv" in ch_data
            assert "flags" in ch_data


class TestAnalyzeEeg:
    def test_analyze_eeg(self, sample_easy_path):
        from ne_eeg_server.tools import analyze_eeg

        result = analyze_eeg(sample_easy_path)

        assert "per_channel" in result
        assert len(result["per_channel"]) > 0
        assert "qc_summary" in result

        for ch_label, ch_data in result["per_channel"].items():
            assert "band_powers_uv2" in ch_data
            assert "relative_band_powers_pct" in ch_data
            assert "delta" in ch_data["band_powers_uv2"]
            assert "alpha" in ch_data["band_powers_uv2"]


class TestReports:
    def test_generate_qc_report(self, sample_easy_path, tmp_path):
        from ne_eeg_server.tools import generate_qc_report

        output = str(tmp_path / "test_qc.pdf")
        result = generate_qc_report(sample_easy_path, output_path=output)

        assert result["pdf_path"] == output
        assert os.path.isfile(output)

    def test_generate_analysis_report(self, sample_easy_path, tmp_path):
        from ne_eeg_server.tools import generate_analysis_report

        output = str(tmp_path / "test_analysis.pdf")
        result = generate_analysis_report(sample_easy_path, output_path=output)

        assert result["pdf_path"] == output
        assert os.path.isfile(output)

class TestLongRecordingQc:
    def test_long_recording_qc_screens_every_channel_epoch(self, sample_easy_path):
        from ne_eeg_server.tools import long_recording_qc
        from ne_eeg_server.qc.labels import CLS, DISCLAIMER

        result = long_recording_qc(sample_easy_path, epoch_s=10, block_s=10)

        assert result["epochs"] == 1 and result["blocks_count"] == 1
        assert result["channels"] == len(result["channel_labels"]) == len(result["per_channel"])
        assert sum(result["class_counts"].values()) == result["epochs"] * result["channels"]
        assert set(result["class_counts"]) == set(CLS)
        assert abs(sum(result["class_pct"].values()) - 100) < 1e-6
        assert 0 <= result["screen_pass_pct"] <= 100
        assert result["segments"][0]["start_h"] == 0 and result["segments"][-1]["end_h"] > 0
        assert result["blocks"][0]["start_s"] == 0 and result["blocks"][0]["end_s"] == 10
        assert result["disclaimer"] == DISCLAIMER
        assert result["thresholds"]["hum_severe"] == 50.0
        assert result["reference_rule"]["minimum_channels"] == 4
        assert "diagnostics_per_channel" not in result

    def test_long_recording_qc_threshold_override_and_diagnostics(self, sample_easy_path):
        from ne_eeg_server.tools import long_recording_qc

        result = long_recording_qc(sample_easy_path, epoch_s=10, block_s=10, thresholds={"hum_severe": 40}, diagnostics=True)

        assert result["thresholds"]["hum_severe"] == 40
        assert set(result["diagnostics_per_channel"]) == set(result["channel_labels"])
        assert result["diagnostics_config"]["events"]["threshold_uv"] == 100.0

    def test_long_recording_qc_rejects_bad_inputs(self, sample_easy_path, tmp_path):
        from ne_eeg_server.tools import long_recording_qc

        with pytest.raises(ValueError):
            long_recording_qc(str(tmp_path / "missing.easy"))
        with pytest.raises(ValueError):
            long_recording_qc(sample_easy_path.replace(".easy", ".info"))
        with pytest.raises(ValueError):
            long_recording_qc(sample_easy_path, epoch_s=10, block_s=10, thresholds={"not_a_key": 1})
        with pytest.raises(ValueError):
            long_recording_qc(sample_easy_path, epoch_s=10, block_s=15)



class TestReportLoaderLayouts:
    """The marker and the timestamp are the last two columns, with or without accelerometer columns."""

    @pytest.mark.parametrize("accelerometer", [True, False])
    def test_load_easy_raw_reads_marker_and_timestamp(self, tmp_path, accelerometer):
        import numpy as np
        from ne_eeg_server.reports.pdf import _load_easy_raw

        n_eeg, n = 8, 6
        eeg = np.arange(n * n_eeg).reshape(n, n_eeg) * 1000
        marker = np.array([0, 0, 7, 0, 0, 0]).reshape(-1, 1)
        stamp = (np.arange(n) * 2).reshape(-1, 1)
        columns = [eeg] + ([np.zeros((n, 3), dtype=int)] if accelerometer else []) + [marker, stamp]
        easy = tmp_path / "recording.easy"
        np.savetxt(easy, np.hstack(columns), fmt="%d", delimiter="\t")
        easy.with_suffix(".info").write_text("".join(f"Channel {i + 1}: CH{i + 1}\n" for i in range(n_eeg)))

        eeg_uV, triggers, timestamps, names = _load_easy_raw(str(easy))

        assert names == [f"CH{i + 1}" for i in range(n_eeg)]
        assert eeg_uV.shape == (n, n_eeg) and eeg_uV[1, 0] == 8.0
        assert triggers.tolist() == [0, 0, 7, 0, 0, 0]
        assert timestamps.tolist() == [0, 2, 4, 6, 8, 10]

    def test_load_easy_raw_rejects_too_few_columns(self, tmp_path):
        import numpy as np
        from ne_eeg_server.reports.pdf import _load_easy_raw

        easy = tmp_path / "recording.easy"
        np.savetxt(easy, np.zeros((3, 8), dtype=int), fmt="%d", delimiter="\t")
        easy.with_suffix(".info").write_text("".join(f"Channel {i + 1}: CH{i + 1}\n" for i in range(8)))
        with pytest.raises(ValueError, match="columns"):
            _load_easy_raw(str(easy))
