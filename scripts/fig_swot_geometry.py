"""Teaching figure: how SWOT's two antennas measure the look angle (not to scale)."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch, Rectangle, Arc
fig = plt.figure(figsize=(15, 11))
# ---------------- (a) big picture ----------------
ax = fig.add_axes([0.03, 0.52, 0.45, 0.45]); ax.set_xlim(-3, 10); ax.set_ylim(-2.6, 10.5); ax.axis("off")
ax.set_title("(a) The big picture, seen from behind the satellite (NOT to scale)", loc="left", fontsize=12, fontweight="bold")
A1, A2 = np.array([-0.5, 9.0]), np.array([0.5, 9.0]); P = np.array([7.5, 0.0]); N = np.array([0.0, 0.0])
ax.plot([A1[0], A2[0]], [9, 9], "k-", lw=4); ax.plot(*A1, "o", color="tab:blue", ms=12); ax.plot(*A2, "o", color="tab:red", ms=12)
ax.text(-0.6, 9.4, "A1", color="tab:blue", fontsize=12, ha="center", fontweight="bold"); ax.text(0.6, 9.4, "A2", color="tab:red", fontsize=12, ha="center", fontweight="bold")
ax.text(0, 9.9, "boom, 10 m long", ha="center", fontsize=10)
ax.plot([-3, 10], [0, 0], color="saddlebrown", lw=2); ax.text(-2.9, -0.5, "ground", color="saddlebrown")
ax.plot([0, 0], [9, 0], "k--", lw=1); ax.text(0.1, 4.5, "H = 891 km\n(straight down)", fontsize=10)
ax.plot(*N, "kx", ms=10); ax.text(0, -0.6, "N (nadir)\nsame distance\nfrom A1 and A2", ha="center", va="top", fontsize=9)
ax.plot([A1[0], P[0]], [A1[1], P[1]], color="tab:blue", lw=1.5); ax.plot([A2[0], P[0]], [A2[1], P[1]], color="tab:red", lw=1.5)
ax.text(3.2, 5.6, "A1 → P = 893,000.67 m", color="tab:blue", rotation=-50, fontsize=10)
ax.text(4.5, 5.0, "A2 → P = 893,000.00 m", color="tab:red", rotation=-52, fontsize=10)
ax.add_patch(Rectangle((P[0] - 0.25, -0.12), 0.5, 0.24, color="tab:cyan")); ax.text(P[0], -0.6, "P = one water pixel\n(22 m × 11 m patch)\nat Qolujeed", ha="center", va="top", fontsize=9)
ax.annotate("", xy=(P[0], -2.2), xytext=(0, -2.2), arrowprops=dict(arrowstyle="<->")); ax.text(3.75, -2.1, "y = 60 km to the side", ha="center", va="bottom", fontsize=10)
ax.add_patch(Arc((0, 9), 3, 3, theta1=-90, theta2=-90 + np.degrees(np.arctan2(7.5, 9)), color="k")); ax.text(0.35, 7.1, "θ", fontsize=13)
ax.text(6.0, 8.6, "A1 is farther from P\nby only 0.67 m\n(out of 893 km)", fontsize=11, color="tab:blue", bbox=dict(fc="lightyellow", ec="0.6"))
# ---------------- (b) zoom on the boom ----------------
ax = fig.add_axes([0.52, 0.52, 0.46, 0.45]); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("(b) Zoom on the boom, AT THE SATELLITE (angle exaggerated to 30°)", loc="left", fontsize=12, fontweight="bold")
th = np.radians(30); d = np.array([np.sin(th), -np.cos(th)]); B = 10.0
a1, a2 = np.array([0.0, 0.0]), np.array([B, 0.0]); Df = B * np.sin(th); F = a1 + Df * d
L = 11
ax.plot([a1[0], a2[0]], [0, 0], "k-", lw=5)
ax.plot(*a1, "o", color="tab:blue", ms=14); ax.plot(*a2, "o", color="tab:red", ms=14)
ax.text(-0.8, 0.8, "A1", color="tab:blue", fontsize=13, fontweight="bold"); ax.text(B + 0.2, 0.8, "A2", color="tab:red", fontsize=13, fontweight="bold")
ax.text(B / 2, 0.7, "boom B = 10 m", ha="center", fontsize=11)
ax.plot([a1[0], (a1 + (L + Df) * d)[0]], [a1[1], (a1 + (L + Df) * d)[1]], color="tab:blue", lw=2)
ax.plot([a2[0], (a2 + L * d)[0]], [a2[1], (a2 + L * d)[1]], color="tab:red", lw=2)
ax.plot([a2[0], F[0]], [a2[1], F[1]], "k:", lw=2.5)
ax.plot([a1[0], F[0]], [a1[1], F[1]], color="gold", lw=7, alpha=.8, solid_capstyle="butt")
ax.plot(*F, "ko", ms=5); ax.text(F[0] - 0.6, F[1] - 0.5, "F", fontsize=12, fontweight="bold")
# right-angle mark at F
u = d * 0.6; v = (a2 - F) / np.linalg.norm(a2 - F) * 0.6
ax.plot([F[0] + u[0], F[0] + u[0] + v[0], F[0] + v[0]], [F[1] + u[1], F[1] + u[1] + v[1], F[1] + v[1]], "k-", lw=1)
ax.text(F[0] - 7.5, F[1] - 0.5, "Δ = A1's extra\ndistance\n= B × sin θ", fontsize=11, color="darkgoldenrod", fontweight="bold")

ax.add_patch(Arc(a2, 3, 3, theta1=180, theta2=180 + 60, color="k")); ax.text(B - 2.3, -0.9, "θ", fontsize=13)
end1, end2 = a1 + (L + Df) * d, a2 + L * d
ax.text(end1[0] + 0.3, end1[1], "↓ to P (893 km)", color="tab:blue", fontsize=10); ax.text(end2[0] + 0.3, end2[1], "↓ to P (893 km)", color="tab:red", fontsize=10)
ax.text(-7.5, -18.5, "Dotted line A2–F: an imaginary helper line drawn\nat right angles to the two beams.\nFrom F down to P and from A2 down to P\nthe two paths are EXACTLY the same length,\nso the only difference is the gold piece Δ.\n\nAt Qolujeed θ = 3.85°, so Δ = 10 × sin 3.85° = 0.67 m", fontsize=11, bbox=dict(fc="lightyellow", ec="0.6"))
ax.set_xlim(-9, 24); ax.set_ylim(-26, 2)
# ---------------- (c) the pixel on the ground ----------------
ax = fig.add_axes([0.03, 0.04, 0.42, 0.42]); ax.axis("off"); ax.set_aspect("equal")
ax.set_title("(c) The pixel P, ON THE GROUND, seen from above", loc="left", fontsize=12, fontweight="bold")
ax.add_patch(Polygon([[0, 0], [60, 0], [60, 55], [0, 55]], closed=True, color="#d8c3a5"))
ax.add_patch(Polygon([[8, 6], [52, 6], [52, 48], [8, 48]], closed=True, color="#7fb3d5"))
for i in range(0, 61, 11):
    ax.plot([i, i], [0, 55], color="0.3", lw=.6)
for j in range(0, 56, 22):
    ax.plot([0, 60], [j, j], color="0.3", lw=.6)
ax.add_patch(Rectangle((22, 22), 11, 22, fill=False, ec="red", lw=3))
ax.text(27.5, 33, "P", color="red", fontsize=16, ha="center", va="center", fontweight="bold")
ax.annotate("", xy=(33, 46), xytext=(22, 46), arrowprops=dict(arrowstyle="<->", color="red")); ax.text(27.5, 47.5, "11 m across track", color="red", ha="center", fontsize=9)
ax.annotate("", xy=(35, 44), xytext=(35, 22), arrowprops=dict(arrowstyle="<->", color="red")); ax.text(36, 33, "22 m along\ntrack", color="red", fontsize=9)
ax.text(0, -4, "blue = water in the hafir, tan = bank,\ngrid = SWOT pixels at 60 km out", ha="left", va="top", fontsize=9)
ax.text(64, 50, "• Both antennas hear the echo from the WHOLE\n  patch P. They do not point at one spot.\n• The echo is the sum of reflections from\n  everything inside P; the height SWOT gives P\n  is the average height of that patch.\n• Edge pixels (partly bank) get a mixed,\n  wrong height → noise.", fontsize=10, va="top")
ax.set_xlim(-2, 125); ax.set_ylim(-12, 58)
# ---------------- (d) waves at the satellite ----------------
ax = fig.add_axes([0.55, 0.06, 0.42, 0.36]); ax.set_title("(d) What the antennas record, AT THE SATELLITE", loc="left", fontsize=12, fontweight="bold")
x = np.linspace(0, 4, 800)
ax.plot(x, np.sin(2 * np.pi * x) + 2.6, color="tab:red", lw=2); ax.text(-0.05, 2.6, "A2 hears ", ha="right", va="center", color="tab:red", fontsize=11)
ax.plot(x, np.sin(2 * np.pi * (x - 0.3)), color="tab:blue", lw=2); ax.text(-0.05, 0, "A1 hears ", ha="right", va="center", color="tab:blue", fontsize=11)
ax.axvline(0.25, color="tab:red", ls=":", lw=1); ax.axvline(0.55, color="tab:blue", ls=":", lw=1)
ax.annotate("", xy=(0.55, 1.4), xytext=(0.25, 1.4), arrowprops=dict(arrowstyle="<->")); ax.text(0.4, 1.55, "shift", ha="center")
ax.text(0, -1.6, "Same echo from P, but A1's copy has travelled Δ further,\nso its wave arrives shifted. One full wave = 8.4 mm.\nThe size of the shift (the 'phase difference') gives Δ\nto a fraction of a millimetre → θ → height.", fontsize=10, va="top")
ax.set_xlim(-0.6, 4.1); ax.set_ylim(-4, 4); ax.axis("off")
fig.savefig("outputs/explain/swot_geometry.png", dpi=150)
