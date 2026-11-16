"""
Tests for src/evaluation/plotting.py.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src.evaluation import plotting  # noqa: E402


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


# --------------------------------------------------------------------------- #
# RatioPlots: the range of the ratio panels
# --------------------------------------------------------------------------- #
class TestRatioPlotsRatioRange:
    BINS = np.array([0.0, 1.0, 2.0, 3.0])
    TRUTH = np.array([10.0, 10.0, 10.0])

    def finished_plot(self, heights, **kwargs):
        """One feature, one comparison, so the ratio panel is ``axes[1, 0]``."""
        ratio_plots = plotting.RatioPlots(["x"], [self.TRUTH], [self.BINS], **kwargs)
        ratio_plots.add_comparison([np.asarray(heights)], "model", "tab:blue")
        ratio_plots.finalise()
        return ratio_plots.axes[1, 0].get_ylim()

    def test_the_default_range_is_fixed(self):
        """Plots made one after another are compared by eye, so by default
        they share a range whatever the ratios in them."""
        near = self.finished_plot([10.0, 10.5, 9.5])
        far = self.finished_plot([1.0, 30.0, 10.0])

        assert near == far == (0.4, 1.6)

    def test_the_range_can_be_chosen(self):
        limits = self.finished_plot(
            [10.0, 10.5, 9.5], ratio_clip_min=0.9, ratio_clip_max=1.1
        )

        assert limits == (0.9, 1.1)

    def test_none_fits_the_range_to_the_ratios(self):
        limits = self.finished_plot(
            [8.0, 10.0, 13.0], ratio_clip_min=None, ratio_clip_max=None
        )

        # ratios of 0.8 to 1.3, with a margin of 0.1
        assert limits == pytest.approx((0.7, 1.4))

    def test_a_fitted_range_stays_within_zero_and_two(self):
        limits = self.finished_plot(
            [0.5, 10.0, 50.0], ratio_clip_min=None, ratio_clip_max=None
        )

        assert limits == pytest.approx((0.0, 2.0))

    def test_each_end_is_chosen_separately(self):
        limits = self.finished_plot(
            [8.0, 10.0, 13.0], ratio_clip_min=0.5, ratio_clip_max=None
        )

        assert limits == pytest.approx((0.5, 1.4))
