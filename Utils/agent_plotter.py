import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd
import numpy as np

RUN_COLOR = "#84b9f3"

def boltzmann(q, expl_temperature):
    """Boltzmann exploration rule to choose the action."""
    safe_q = q - q.max()
    exp_q = np.exp(safe_q / expl_temperature)
    policy = exp_q / exp_q.sum()
    return policy

class RivestPlotter:
    def __init__(self, tb_path="", model=None):
        if model is None and tb_path == "":
            print("No model or tensorboard path provided"+
                "\nUse plotter.load_model(model) or plotter.load_tb(filepath) to load data.")

        if model is not None:
            self.model = model
        if tb_path != "":
            self.load_tb(tb_path)

    def load_tb(self, tb_path):
        try:
            self.tb_path = tb_path
            self.data = pd.read_csv(tb_path)
            # print(self.data.head())
        except FileNotFoundError:
            print(f"File not found: {tb_path}")
            self.data = pd.DataFrame()

    def load_model(self, model):
        self.model = model

    def _plot_return(self, ax, to_plot):
        # plot return with respect to timestep
        # since r is purely negative, its a steadily decreasing curve
        line_ret, = ax.plot(self.data[to_plot],
                            self.data['ep_return'],
                            alpha=0.5,
                            label='Return')
        ax.set_title(f'Return over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('Return')

        # plot the episode total return on its own y-axis (right-hand side)
        # This gives a better indication of the agent's performance over time
        ep_ends = self.data[self.data['timestep'] % 5555 == 0]
        ax2 = ax.twinx()
        line_ep, = ax2.plot(ep_ends[to_plot],
                            ep_ends['ep_return'],
                            'o-', color='r',
                            label='Episode return')
        ax2.set_ylabel('Episode return')
        ax2.tick_params(axis='y')

        # one legend covering lines from both axes
        ax.legend(handles=[line_ret, line_ep])

    def _plot_td_error(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['td_err_mean'])
        ax.axhline(y=0, color='g', linestyle='--', label='Ideal')
        ax.set_title(f'TD Error over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('TD Error')

    def _plot_mean_cos(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['mean_cos'])
        ax.set_title(f'Mean Cosine similarity of U rows over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('Mean Cosine similarity')
        ax.axhline(y=1, color='r', linestyle='--', label='Same direction')
        ax.set_ylim(0, 1.1)

    def _plot_h_mean(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['h_mean'])
        ax.set_title(f'h_mean over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('h_mean')

    def _plot_f_prime(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['f_prime'])
        ax.set_title(f'f_prime over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('f_prime')
        ax.axhline(y=0, color='r', linestyle='--', label='Cortex died')
        ax.legend()

    def _plot_entropy(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['entropy'])
        print(self.data['entropy'])
        ax.set_title(f'entropy over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('entropy')
        ax.axhline(y=0, color='r', linestyle='--', label='No exploration')
        ax.legend()

    def training_curves(self, to_plot='timestep'):
        fig, axes = plt.subplots(3, 2, figsize=(10, 8))
        axes = axes.flatten()

        # Plot curves of interest
        self._plot_return(axes[0], to_plot)
        self._plot_td_error(axes[1], to_plot)
        self._plot_mean_cos(axes[2], to_plot)
        self._plot_h_mean(axes[3], to_plot)
        self._plot_f_prime(axes[4], to_plot)
        self._plot_entropy(axes[5], to_plot)

        for ax in axes:
            ax.grid(True, linestyle='--')
            # Episodes are integers: only put ticks on whole numbers
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        fig.tight_layout()
        plt.show()

    def policy_curves(self, n=101):
        # 0. set up the plot
        fig, ax = plt.subplots(2, 1, figsize=(8, 6))

        # 1. a level sweep: constant bbpow
        levels = np.linspace(-2.5, 4, n)
        q_values = np.zeros((len(levels), len(self.model.action_space)))
        policies = np.zeros((len(levels), len(self.model.action_space)))

        # 2. compute policies for each level
        for i, level in enumerate(levels):
            synth_envelope = np.array([level] * 13)
            fwd = self.model.policy.forward(synth_envelope)
            q_values[i] = fwd['Q(s, .)']
            policies[i] = boltzmann(fwd['Q(s, .)'], self.model.cfg.expl_temperature)

        # 3. plot the policies
        for i, action in enumerate(self.model.action_space):
            ax[0].plot(levels, policies[:, i],
                    label=f'action={action}')
        ax[0].set_xlabel('Level')
        ax[0].set_ylabel('Policy')
        ax[0].legend()

        # 4. plot expected amplitudes & greedy amplitude
        # Expected amplitude: E|u| = Σ_a π(a)·|u_a|
        expected_amplitudes = np.sum(policies * self.model.action_space, axis=1)
        ax[1].plot(levels, expected_amplitudes*5, color=RUN_COLOR, label='expected')

        # By definition greedy action chosen from max Q-value
        greedy_amplitudes = np.asarray(self.model.action_space)[q_values.argmax(axis=1)]

        ax[1].plot(levels, greedy_amplitudes*5, color='r', label='greedy')
        ax[1].set_xlabel('Level')
        ax[1].set_ylabel('Expected Amplitude / V')
        ax[1].legend()

        plt.tight_layout()
        plt.show()

    def _overlay_visits(self, ax, observations, ramp,
                        levels, slopes, bins=40):
        L = observations.mean(axis=1)
        S = observations @ ramp / (ramp @ ramp)     # least-squares slope
        counts, L_edges, S_edges = np.histogram2d(
            L, S, bins=bins, range=[[levels[0], levels[-1]], [slopes[0], slopes[-1]]])
        print(f"{1 - counts.sum() / len(L):.1%} of visited states fall outside the plot")

        # count thresholds whose bins hold 50/90/99% of the plotted visits
        sorted_counts = np.sort(counts.ravel())[::-1]
        mass = np.cumsum(sorted_counts) / counts.sum()
        labels = {sorted_counts[np.searchsorted(mass, p)]: f'{p:.0%}' for p in (0.99, 0.9, 0.5)}

        contours = ax.contour((L_edges[:-1] + L_edges[1:]) / 2,
                                (S_edges[:-1] + S_edges[1:]) / 2,
                                counts.T, levels=sorted(labels), colors='w', linewidths=1)
        ax.clabel(contours, fmt=labels, fontsize=8)

    def policy_heatmap(self, n=101, observations=None):
        # 1. grid of levels and slopes (normalised units, like the observations)
        levels = np.linspace(-2.5, 4, n)
        slopes = np.linspace(-4, 4, n)

        # x_k = L + S*(6-k)/12, k=0 is the newest lag
        ramp = (6 - np.arange(13)) / 12
        amplitudes = 5 * np.abs(self.model.action_space)   # |u_a| in volts

        # 2. E|u| = Σ_a π(a)·|u_a| for each (S, L)
        expected = np.zeros((len(slopes), len(levels)))    # rows = y, cols = x
        for i, S in enumerate(slopes):
            for j, L in enumerate(levels):
                q = self.model.policy.forward(L + S * ramp)['Q(s, .)']
                expected[i, j] = boltzmann(q, self.model.cfg.expl_temperature) @ amplitudes

        # 3. plot
        fig, ax = plt.subplots(figsize=(7, 5))
        mesh = ax.pcolormesh(levels, slopes, expected, shading='nearest',
                                cmap='viridis', vmin=0, vmax=5)
        fig.colorbar(mesh, ax=ax, label='E|u| / V')
        ax.axhline(0, color='w', linestyle='--', linewidth=1)  # S=0: the policy_curves sweep

        if observations is not None:
            self._overlay_visits(ax, observations, ramp, levels, slopes)

        ax.set_xlabel('Level L (window mean, normalised)')
        ax.set_ylabel('Slope S (newest - oldest, normalised)')
        fig.tight_layout()
        plt.show()

if __name__ == "__main__":
    # plotter = RivestPlotter(tb_path="Contribution/logs/tensorboard/rivest_env0_100000_seed0_20261214-172531.csv")
    # plotter.training_curves(to_plot='timestep')

    from eval import load_model
    from Configs.rl_config import RLConfig

    rl_cfg = RLConfig()
    # model, _ = load_model("Contribution/models/rivest_env0_555500_seed0_20261222-201518.npz", rl_cfg)
    plotter = RivestPlotter(tb_path="Contribution/logs/tensorboard/rivest_env0_777700_seed3_20261225-055826.csv")
    plotter2 = RivestPlotter(tb_path="Contribution/logs/tensorboard/rivest_env0_777700_seed4_20261225-055833.csv")
    plotter.training_curves(to_plot='episode')
    plotter2.training_curves(to_plot='episode')
    # plotter.policy_curves()
    # plotter.policy_heatmap()
