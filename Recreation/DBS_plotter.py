import logging
logger = logging.getLogger(__name__)

import numpy as np
import matplotlib.pyplot as plt

from environment.utils import units2sec

LOW_BETA = (12.5, 21)    # [Hz], band used in the env's reward
HIGH_BETA = (21, 33.5)   # [Hz]
PSD_FREQ_RANGE = (1, 50) # [Hz], range shown in PSD plot (skips DC bin)


class DBS_Plotter:
    """
    Plots the state LFP signal and PSD over time.
    """
    def __init__(self, s0, psd_dt, figsize=(10, 8)):
        """
        Plotting module for DBS state LFP signals and PSD.
        This slows performance drastically.

        Arguments:
            s0 : initial state signal
            psd_dt : time step for PSD calculation (units2sec(env.params_dict['verbose_dt']))

        Usage:
            plotter = DBS_Plotter(s, psd_dt) # initialise
            plotter.update(s) # in the loop
        """
        # set interactive graph on
        plt.ion()

        # wide signal trace on top, two square plots underneath
        self.fig, ax = plt.subplot_mosaic(
            [["signal", "signal"],
             ["psd",    "phase"]],
            figsize=figsize,
            height_ratios=[1, 2],
            layout="constrained",
        )

        # Signal plot
        self.ax_signal = ax["signal"]
        self._init_signal_plot(s0)

        # PSD plot
        self.ax_psd = ax["psd"]
        self.psd_dt = psd_dt
        self._init_psd_plot(s0)

        self.ax_phase = ax["phase"]

        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("Log10(PSD) (Volts^2/Hz)")
        self.ax_psd.set_title("State PSD")
        self.ax_phase.set_xlabel("state signal (units?)")
        self.ax_phase.set_ylabel("Phase (radians)")
        self.ax_phase.set_title("State LFP Phase")

    def _init_signal_plot(self, s0):
        self.signal_line, = self.ax_signal.plot(s0[0])
        self.ax_signal.set_xlabel("n_steps (units?)")
        self.ax_signal.set_ylabel("LFP (microvolts?)")
        self.ax_signal.set_title("State LFP signal")

    def _init_psd_plot(self, s0):
        self.psd_line, = self.ax_psd.plot(*self._calc_psd(s0[0]))
        self.ax_psd.set_xlim(PSD_FREQ_RANGE)    # only show freq range of interest
        self.ax_psd.set_yscale("log")           # log scale for PSD
        self.ax_psd.set_ylim(10e-6, 10e-2)
        # highlight low and high beta frequency ranges
        self.ax_psd.axvspan(*LOW_BETA, alpha=0.15, color="blue", label="Low beta")
        self.ax_psd.axvspan(*HIGH_BETA, alpha=0.15, color="red", label="High beta")
        self.ax_psd.legend()


    def _calc_psd(self, sig):
        n = sig.shape[0]
        power = np.abs(np.fft.rfft(sig) / n)**2 * 2
        freq = np.fft.rfftfreq(n, self.psd_dt)
        return freq, power

    def update(self, s_new):
        if not plt.fignum_exists(self.fig.number):  # stop when the window is closed
            return

        self.signal_line.set_ydata(s_new[0])
        freq, power = self._calc_psd(s_new[0])
        self.psd_line.set_xdata(freq)
        self.psd_line.set_ydata(power)


        # rescale axes to fit the growing signal
        # self.ax_signal.relim()
        # self.ax_signal.autoscale_view()

        self.fig.canvas.draw_idle()
        plt.pause(0.001)





def main():
    import DBS_Gym_handler as dbs_gym

    # create environment
    env = dbs_gym.create_DBS_env(seed=SEED, env=ENV)
    psd_dt = units2sec(env.params_dict['verbose_dt'])
    s, _ = env.reset(seed=SEED)

    # initialize plotter
    plotter = DBS_Plotter(s, psd_dt)

    # simulate and plot
    for _ in range(N_STEPS):
        s2, r, done, truncated, info = env.step(env.action_space.sample())

        plotter.update(s2)

        s = s2

if __name__ == "__main__":
    LOG_FILE = "logs/plotter.log"

    SEED = 0
    ENV = "env0"
    N_STEPS = 100


    # Set up logging
    logging.basicConfig(filename=LOG_FILE,
                        level=logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")


    main()
