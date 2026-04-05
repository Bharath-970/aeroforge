import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Polygon

def animate_flight(telemetry: list[dict], weather_config=None, save_path=None):
    """
    Renders an offline matplotlib animation of the rocket flight given telemetry data.
    telemetry should contain: t, alt, posX, vz, vx, throttle, pitch, wind_speed, wind_dir
    """
    if not telemetry:
        return

    fig, ax = plt.subplots(figsize=(8, 10))
    # Make background look like sky
    ax.set_facecolor("#87CEEB" if not weather_config or not weather_config.rain else "#5c6b73")

    # Gauge text
    gauge_text = ax.text(0.05, 0.95, '', transform=ax.transAxes,
                         verticalalignment='top', fontname='monospace',
                         bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))

    weather_text = ax.text(0.95, 0.95, '', transform=ax.transAxes,
                           horizontalalignment='right', verticalalignment='top',
                           fontname='monospace', bbox=dict(facecolor='white', alpha=0.8, edgecolor='black'))
                           
    if weather_config:
        w_desc = weather_config.description + "\n"
        if weather_config.rain:
            w_desc += "RAIN: ACTIVE\n"
        w_desc += f"TURB: {weather_config.turbulence_intensity.upper()}\n"
    else:
        w_desc = "CLEAR CONDITIONS\n"

    # Rocket dimensions (scaled up slightly for visibility)
    # Let's say rocket is 50m tall, 5m wide
    width = 10
    height = 50

    rocket_body = Rectangle((-width/2, 0), width, height, facecolor='white', edgecolor='black', zorder=3)
    ax.add_patch(rocket_body)

    # Plume polygon
    plume = Polygon([[0,0], [0,0], [0,0]], facecolor='orange', edgecolor='red', alpha=0.8, zorder=2)
    ax.add_patch(plume)

    # Wind arrow using quiver
    wind_q = ax.quiver([0], [0], [0], [0], color='blue', scale=500, width=0.015, zorder=4)

    # Ground
    ax.axhline(0, color='green', linewidth=4, zorder=1)

    max_alt = max([max(d['alt'], 0) for d in telemetry]) + 100
    ax.set_ylim(-50, max_alt)
    ax.set_xlim(-max_alt/2, max_alt/2)
    ax.set_xlabel("Horizontal Position (m)")
    ax.set_ylabel("Altitude (m)")
    ax.set_title("AERO Weather Simulation")

    # For smooth animation, let's step it
    steps = len(telemetry)
    # Default matplotlib FuncAnimation frames
    def update(frame):
        d = telemetry[frame]
        x = d.get('posX', 0.0)
        y = d.get('alt', 0.0)
        pitch = d.get('pitch', 0.0)  # rad

        # Center camera on rocket Y, but keep fixed if near ground
        cam_y = max(y, 100)
        ax.set_ylim(cam_y - 150, cam_y + 150)
        ax.set_xlim(x - 150, x + 150)

        # Rotate rocket using translation + rotation
        # A simple way without full transform is just recreating the polygon or using transforms
        t = plt.matplotlib.transforms.Affine2D().rotate_around(x, y + height/2, pitch) + ax.transData
        rocket_body.set_xy((x - width/2, y))
        rocket_body.set_transform(t)

        # Plume size based on throttle
        throttle = d.get('throttle', 0.0)
        plume_len = 40 * throttle
        # Points: base left, base right, tip
        px = [x - width/2, x + width/2, x]
        py = [y, y, y - plume_len]
        plume.set_xy(np.column_stack([px, py]))
        plume.set_transform(t)

        # Wind arrow
        wind_u = d.get('wind_u', 0.0)
        wind_w = d.get('wind_w', 0.0)
        # Place arrow near rocket
        wind_q.set_offsets(np.column_stack([[x - 30], [y + height/2]]))
        wind_q.set_UVC(wind_u, wind_w)

        # Update gauges
        g_str = f"T+{d['t']:.1f}s\n"
        g_str += f"ALT: {y:7.1f} m\n"
        g_str += f"VZ : {d['vz']:7.1f} m/s\n"
        g_str += f"VX : {d['vx']:7.1f} m/s\n"
        g_str += f"THR: {throttle*100:5.1f}%\n"
        g_str += f"PCH: {np.degrees(pitch):5.1f}°\n"
        gauge_text.set_text(g_str)
        
        wt = w_desc + f"WIND: {np.hypot(wind_u, wind_w):4.1f} m/s"
        weather_text.set_text(wt)

        return rocket_body, plume, gauge_text, weather_text, wind_q

    ani = animation.FuncAnimation(fig, update, frames=steps, interval=50, blit=False)
    
    if save_path:
        ani.save(save_path, writer='pillow', fps=20)
    else:
        plt.show()

