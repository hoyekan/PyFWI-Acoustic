"""Draw the implemented FWI workflows as reproducible PNG and editable SVG assets.

Run from any directory with the project's Matplotlib dependency available.
The diagrams summarize _inversion.FWI and wave_propagation.WavePropagator;
the shared discrete_implementation.tex remains the mathematical specification.
This script draws documentation only and does not run a simulation.
"""

from pathlib import Path
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as DrawingPath
from matplotlib.transforms import Bbox


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = (
    ROOT / "theory/README___Seismic_Wave_Propagation_and_Adjoint_Gradient_Computation"
)
INK = "#17324d"
MUTED = "#46586b"
BLUE = "#236994"
TEAL = "#087d78"
PURPLE = "#7044a1"
EDGE = "#cbd5df"


class Diagram:
    """Small print-oriented layout with checks against clipped card text."""

    def __init__(self, height, limit, title, subtitle):
        self.figure, self.axes = plt.subplots(figsize=(7.5, height))
        self.figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
        self.axes.set(xlim=(0, 100), ylim=(0, limit))
        self.axes.axis("off")
        self.figure.patch.set_facecolor("white")
        self.cards = []
        self.axes.text(8, limit - 6, title, fontsize=17, fontweight="bold", color=INK)
        self.axes.text(8, limit - 12, subtitle, fontsize=10.5, color=MUTED)

    def box(
        self, x, y, width, height, title, body, color=BLUE, fill="#f3f7fb", size=11
    ):
        self.axes.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.2,rounding_size=1.2",
                linewidth=1.0,
                edgecolor=EDGE,
                facecolor=fill,
                zorder=2,
            )
        )
        self.axes.plot(
            [x + 1.7, x + 1.7],
            [y + 2.3, y + height - 2.3],
            color=color,
            linewidth=2.5,
            solid_capstyle="round",
            zorder=3,
        )
        heading = self.axes.text(
            x + 3.3,
            y + height - 1.7,
            title,
            va="top",
            fontsize=11.5 if width > 50 else 10.9,
            fontweight="bold",
            color=color,
            zorder=4,
        )
        content = self.axes.text(
            x + 3.3,
            y + height - 5.8,
            body,
            va="top",
            fontsize=size,
            linespacing=1.23,
            color=INK,
            zorder=4,
        )
        self.cards.append(((x, y, width, height), heading, content))

    def arrow(self, points, color=INK, dashed=False):
        path = DrawingPath(
            points, [DrawingPath.MOVETO] + [DrawingPath.LINETO] * (len(points) - 1)
        )
        self.axes.add_patch(
            FancyArrowPatch(
                path=path,
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.25,
                linestyle=(0, (4, 3)) if dashed else "solid",
                color=color,
                zorder=1,
            )
        )

    def note(self, x, y, text, size=9.5, align="left", color=MUTED):
        return self.axes.text(
            x, y, text, fontsize=size, color=color, ha=align, va="top", linespacing=1.3
        )

    def save(self, stem):
        self.figure.canvas.draw()
        renderer = self.figure.canvas.get_renderer()
        for (x, y, width, height), heading, content in self.cards:
            outer = Bbox.from_extents(
                *self.axes.transData.transform(
                    ((x + 2.5, y + 0.9), (x + width - 1.0, y + height - 1.0))
                ).ravel()
            )
            for text in (heading, content):
                bounds = text.get_window_extent(renderer)
                if not (
                    outer.x0 <= bounds.x0
                    and bounds.x1 <= outer.x1
                    and outer.y0 <= bounds.y0
                    and bounds.y1 <= outer.y1
                ):
                    raise ValueError(
                        f"Card text exceeds its bounds: {text.get_text()}\n"
                        f"text={bounds.bounds}; available={outer.bounds}"
                    )
            if (
                content.get_window_extent(renderer).y1
                >= heading.get_window_extent(renderer).y0
            ):
                raise ValueError(f"Card heading/body overlap: {heading.get_text()}")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for extension in ("png", "svg"):
            path = OUTPUT / f"{stem}.{extension}"
            metadata = (
                {"Date": None, "Creator": "PyFWI-Acoustic"}
                if extension == "svg"
                else {"Software": "PyFWI-Acoustic"}
            )
            with tempfile.NamedTemporaryFile(
                dir=OUTPUT, prefix=".workflow-", suffix=f".{extension}", delete=False
            ) as stream:
                temporary = Path(stream.name)
            try:
                self.figure.savefig(
                    temporary,
                    format=extension,
                    dpi=300,
                    facecolor="white",
                    metadata=metadata,
                )
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
            print(path.relative_to(ROOT), flush=True)
        plt.close(self.figure)


def inversion_workflow():
    """Shared FWI driver: conventional objective or selected-gradient norm."""
    diagram = Diagram(
        9.3,
        160,
        "Shared FWI driver",
        "Trial model -> objective and raw derivative -> constrained update",
    )
    diagram.box(
        8,
        130,
        84,
        13,
        "0  FIX THE EXPERIMENT",
        "Observed pressure, source wavelet, acquisition, grid and stencil.\nFix the velocity bound, sponge, recording grid and band/block schedule.",
        size=10.4,
    )
    diagram.box(
        8,
        109,
        84,
        16,
        "1  VALIDATE AND PREPARE A TRIAL MODEL",
        r"Positive $v_p,\rho$; $\kappa=\rho v_p^2$, $m=1/\kappa$."
        + "\nEdge-extend model fields; use fixed damping and stable internal substeps.",
        size=10.8,
    )
    diagram.box(
        8,
        87,
        84,
        16,
        "2  FORWARD MODEL ALL SHOTS",
        "Save selected pre-kick (p,v) states; inject, then record when due.\nUpdate velocity before pressure; the final sample has no following step.",
        color=TEAL,
        fill="#eff8f6",
        size=10.5,
    )
    diagram.box(
        8,
        65,
        84,
        16,
        "3  COMPUTE DATA MISFIT AND ITS RAW GRADIENT",
        "Differentiate the full gain/filter chain; use the transpose adjoint.\nReplay intervals forward; include source/density terms, fold padding\nand apply the physical parameter chain rule.",
        size=10.3,
    )
    diagram.box(
        8,
        42,
        39,
        17,
        "4a  CONVENTIONAL",
        r"Use $J$ and its raw" + "\nphysical model gradient.",
        color=BLUE,
        size=11.2,
    )
    diagram.box(
        53,
        42,
        39,
        17,
        r"4b  GRADIENT NORM $\Phi$",
        r"$g=\sum_j\nabla_m J_j|_\rho$; $\Phi=\frac{1}{2}g^\top g$."
        + "\nRun the additional "
        + r"$\mu$/$\eta$"
        + " chains.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.4,
    )
    diagram.box(
        8,
        19,
        84,
        18,
        "5  OPTIMIZE THE SELECTED PARAMETER BLOCKS",
        "Map to optimizer coordinates and add regularizers outside J or Phi.\nBounded L-BFGS, nonlinear CG or steepest descent; positive scaling.\nUse raw derivatives: g_smooth=0, energy_balancing=False.",
        color=TEAL,
        fill="#eff8f6",
        size=10.5,
    )
    for high, low in ((130, 125), (109, 103), (87, 81)):
        diagram.arrow([(50, high), (50, low)])
    diagram.arrow([(50, 65), (50, 62), (27.5, 62), (27.5, 59)], BLUE)
    diagram.arrow([(50, 62), (72.5, 62), (72.5, 59)], PURPLE)
    diagram.arrow([(27.5, 42), (27.5, 40), (50, 40), (50, 37)], BLUE)
    diagram.arrow([(72.5, 42), (72.5, 40), (50, 40)], PURPLE)
    diagram.arrow([(8, 28), (3.5, 28), (3.5, 117), (8, 117)], TEAL, dashed=True)
    diagram.axes.text(
        1.5,
        74,
        "next trial / accepted update",
        rotation=90,
        fontsize=9,
        ha="center",
        va="center",
        color=TEAL,
    )
    diagram.note(
        50,
        12,
        "Continue the band/block schedule; return model and terminal costs.",
        align="center",
        size=10,
    )
    diagram.note(
        50,
        6.3,
        "GaussNewtonFWI is a separate conventional-L2 driver using physical tangent/adjoint actions.",
        align="center",
        size=8.5,
    )
    diagram.save("waveprop_flowchart_1")


def derivative_schedule():
    """Source/checkpoint timing and the implemented complete Phi derivative."""
    diagram = Diagram(
        10.0,
        170,
        "Propagation and derivative schedule",
        "Exact source/recording order, forward replay and complete gradient-norm chains",
    )
    diagram.note(7, 151, "A  FORWARD STATE / REPLAY", size=11.5, color=TEAL)
    diagram.note(54, 151, r"B  GRADIENT-NORM DERIVATIVE", size=11.5, color=PURPLE)
    diagram.box(
        7,
        127,
        41,
        18,
        "A1  PRE-KICK CHECKPOINT",
        r"Store selected $(p_n,v_n)$ states" + "\nin host RAM, before the source kick.",
        color=TEAL,
        fill="#eff8f6",
        size=10.5,
    )
    diagram.box(
        7,
        100,
        41,
        22,
        r"A2  RECORDING TIMES $n=kL$",
        r"$f_n=\Delta t_{rec}\,s_k e_{src}$"
        + "\n"
        + r"$\widetilde p_n=p_n+Kf_n$; record $d_k=P\widetilde p_n$."
        + "\nInclude both recording endpoints.",
        color=TEAL,
        fill="#eff8f6",
        size=10.3,
    )
    diagram.box(
        7,
        70,
        41,
        25,
        r"A3  ONLY IF $n<N$: STEP $A$",
        r"$v_{n+1}=S_vv_n-h\mathcal{R}G\widetilde p_n$"
        + "\n"
        + r"$p_{n+1}=S_p\widetilde p_n-hKDv_{n+1}$"
        + "\nThen advance n and repeat A1-A3.\nAt n=N, stop after A2: no state step.",
        color=TEAL,
        fill="#eff8f6",
        size=10.4,
    )
    diagram.box(
        7,
        37,
        41,
        25,
        "DURING DERIVATIVE PASSES",
        "Load an interval's left checkpoint.\nReplay its states forward with A;\ncache states in host RAM.\nRead cached states in reverse order\nwhile applying the transpose adjoint.",
        color=BLUE,
        size=10.2,
    )
    diagram.arrow([(27.5, 127), (27.5, 122)], TEAL)
    diagram.arrow([(27.5, 100), (27.5, 95)], TEAL)
    diagram.arrow([(7, 78), (3.8, 78), (3.8, 136), (7, 136)], TEAL, dashed=True)
    diagram.note(
        7,
        29,
        "chpr=0 is forward-only. Gradients need\ncheckpoint endpoints 0 and N.",
        size=10,
    )
    diagram.box(
        54,
        127,
        41,
        18,
        r"B1  CONVENTIONAL ADJOINT $\lambda$",
        r"$\lambda_n=A^\top\lambda_{n+1}+(a_n,0)$"
        + "\n"
        + r"$a_n=P^\top r_k$ at $n=kL$; otherwise zero."
        + "\nTranspose, then scatter; sum and fold.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.0,
    )
    diagram.box(
        54,
        97,
        41,
        25,
        r"B2  FORWARD $\mu$ CHAIN",
        r"Use scaled weight $w=E(g/scale)$."
        + "\n"
        + r"$\mu_n=A\mu_{n-1}+(q_{\mu,n},0)$"
        + "\n"
        + r"$q_{\mu,n}=w\kappa^2(hDv_n-f_n)$"
        + "\nSave (p,v) pre-kick; mu post-source.\nRecord all z=P mu receiver traces.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.2,
    )
    diagram.box(
        54,
        76,
        41,
        16,
        "B3  DATA CURVATURE",
        r"Apply $C_{dd}$ to full receiver traces."
        + "\n"
        + r"L2 with gain/filter: $C_{dd}=a^2 F^\top F$.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.0,
    )
    diagram.box(
        54,
        50,
        41,
        21,
        r"B4  BACKWARD $\lambda$ AND $\eta$",
        "Forward-replay (p,v,mu) intervals.\nTranspose; data sources from Cdd z\nand distributed coupling terms.\nAccumulate both chains + sources.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.0,
    )
    diagram.box(
        54,
        24,
        41,
        21,
        "B5  COMPLETE GRADIENT",
        "Fold padding; restore the chain scale.\n"
        + r"Explicit $-2\kappa g^2$ term in $m$ coordinates."
        + "\nApply velocity/density chain rules.",
        color=PURPLE,
        fill="#f6f1fb",
        size=10.0,
    )
    for high, low in ((127, 122), (97, 92), (76, 71), (50, 45)):
        diagram.arrow([(74.5, high), (74.5, low)], PURPLE)
    diagram.note(
        50,
        18,
        r"$h=\Delta t_{int}$; $\Delta t_{rec}=Lh$; $\kappa=\rho v_p^2$; $K=\operatorname{diag}(\kappa)$; $\mathcal{R}=\operatorname{diag}(1/\rho,1/\rho)$.",
        align="center",
        size=10,
    )
    diagram.note(
        50,
        11,
        r"$g=\sum_j\nabla_m J_j|_\rho$, $\Phi=\frac{1}{2}g^\top g$. The outer derivative includes both velocity and density.",
        align="center",
        size=10,
    )
    diagram.note(
        50,
        4.5,
        "Fixed sponge factors S; source and padding derivatives are retained. See discrete_implementation.tex.",
        align="center",
        size=8.7,
    )
    diagram.save("waveprop_flowchart_2")


def main():
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "pyfwi-acoustic-workflows",
        }
    ):
        inversion_workflow()
        derivative_schedule()


if __name__ == "__main__":
    main()
