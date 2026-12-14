"""Teaching figure: why SWOT's across-track pixel width = 0.75 m / sin(theta) (angle exaggerated)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Arc
fig = plt.figure(figsize=(15, 7.5))
# (a) ground zoom
ax = fig.add_axes([0.02, 0.05, 0.55, 0.88]); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(a) Two spots on the ground, Q1 and Q2, one pixel-width apart (angle exaggerated to 30°)", loc="left", fontsize=12, fontweight="bold")
th = np.radians(30); up = np.array([-np.sin(th), np.cos(th)])   # direction from ground back up to the satellite (satellite is up-left)
Q1, Q2 = np.array([0.0, 0.0]), np.array([10.0, 0.0]); L = 13
ax.plot([-6, 18], [0, 0], color="saddlebrown", lw=3); ax.text(17.5, -0.9, "ground", color="saddlebrown", ha="right")
for Q, c, lab in [(Q1, "tab:green", "Q1"), (Q2, "tab:purple", "Q2")]:
    E = Q + L * up; ax.plot([Q[0], E[0]], [Q[1], E[1]], color=c, lw=2); ax.plot(*Q, "o", color=c, ms=11)
    ax.text(Q[0], -1.2, lab, color=c, ha="center", fontsize=13, fontweight="bold")
    ax.text(E[0] - 0.3, E[1] + 0.4, "↖ to the satellite\n    (893 km)", color=c, fontsize=10)
G = Q2 + 10 * np.sin(th) * up     # foot of perpendicular from Q1 onto Q2's ray
ax.plot([Q1[0], G[0]], [Q1[1], G[1]], "k:", lw=2.5)
ax.plot([Q2[0], G[0]], [Q2[1], G[1]], color="gold", lw=8, alpha=.85, solid_capstyle="butt")
ax.plot(*G, "ko", ms=5); ax.text(G[0] + 0.4, G[1] + 0.1, "G", fontsize=12, fontweight="bold")
u = -up * 0.6; v = (Q1 - G) / np.linalg.norm(Q1 - G) * 0.6
ax.plot([G[0] + u[0], G[0] + u[0] + v[0], G[0] + v[0]], [G[1] + u[1], G[1] + u[1] + v[1], G[1] + v[1]], "k-", lw=1)
ax.annotate("", xy=(10, -2.6), xytext=(0, -2.6), arrowprops=dict(arrowstyle="<->", lw=1.5)); ax.text(5, -3.3, "Δy = pixel width on the ground", ha="center", fontsize=11, va="top")
ax.add_patch(Arc(Q2, 4, 4, theta1=90, theta2=120, color="k")); ax.text(Q2[0] - 0.9, Q2[1] + 2.4, "θ", fontsize=13)
ax.plot([Q2[0], Q2[0]], [0, 3.2], "k--", lw=1); ax.text(Q2[0] + 0.2, 3.0, "vertical", fontsize=9)
ax.text(12.0, 2.0, "gold = Q2's EXTRA distance\nto the satellite\n= Δy × sin θ", color="darkgoldenrod", fontsize=11, fontweight="bold")
ax.text(-5.5, 9.5, "Dotted line Q1–G: helper line at right angles\nto the rays. From Q1 and from G up to the\nsatellite the distances are equal, so Q2 is\nfarther by just the gold piece.", fontsize=10, bbox=dict(fc="lightyellow", ec="0.6"))
ax.set_xlim(-6.5, 19); ax.set_ylim(-4.5, 14)
# (b) table/explanation
ax = fig.add_axes([0.58, 0.05, 0.41, 0.88]); ax.axis("off")
ax.set_title("(b) Putting in the numbers", loc="left", fontsize=12, fontweight="bold")
txt = ("1. The radar can only tell two echoes apart if their\n"
       "   distances to the satellite differ by at least\n"
       "        δr = 0.75 m     (set by SWOT's 200 MHz pulse:\n"
       "                          c / (2 × 200 MHz) = 0.75 m)\n\n"
       "2. From the drawing, moving Δy sideways on the ground\n"
       "   changes the distance by   Δy × sin θ\n\n"
       "3. Set that equal to 0.75 m and solve:\n"
       "        Δy × sin θ = 0.75 m\n"
       "        Δy = 0.75 m ÷ sin θ\n\n"
       "4. Examples\n"
       "   distance out    θ        sin θ     pixel width\n"
       "   10 km           0.64°    0.0112    ≈ 67 m\n"
       "   30 km           1.93°    0.0336    ≈ 22 m\n"
       "   60 km (Qolujeed) 3.85°   0.0672    ≈ 11 m\n"
       "   straight below  0°       0         ∞  (no resolution)\n\n"
       "Check at Qolujeed with plain Pythagoras:\n"
       "   distance to y = 60,000.0 m:  √(891,000² + 60,000.0²) = 893,017.9 m\n"
       "   distance to y = 60,011.2 m:  √(891,000² + 60,011.2²) = 893,018.6 m\n"
       "   difference ≈ 0.75 m  → 11.2 m on the ground = one pixel")
ax.text(0, 0.97, txt, va="top", fontsize=10, family="monospace")
fig.savefig("outputs/explain/swot_pixel_width.png", dpi=150)
