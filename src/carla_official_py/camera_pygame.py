"""Pygame replacement for camera.py (no OpenCV / cv2 needed).

Connects to a running CARLA server, spawns a Tesla Model 3 on autopilot,
attaches an RGB camera, and displays the live feed in a pygame window.
Close the window or press ESC to stop and clean up the actors.
"""
import time
import carla
import pygame
import numpy as np

IM_WIDTH = 640
IM_HEIGHT = 480


def process_img(image, state):
    arr = np.frombuffer(image.raw_data, dtype=np.uint8)
    arr = arr.reshape((IM_HEIGHT, IM_WIDTH, 4))[:, :, :3]  # BGRA -> BGR
    # Convert BGR to RGB for pygame
    frame = np.transpose(arr[:, :, ::-1], (1, 0, 2)).copy()
    state["surface"] = pygame.surfarray.make_surface(frame)


def main():
    pygame.init()
    display = pygame.display.set_mode((IM_WIDTH, IM_HEIGHT))
    pygame.display.set_caption("CARLA RGB Camera (pygame) - ESC to quit")
    clock = pygame.time.Clock()

    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)
    world = client.get_world()

    bp_lib = world.get_blueprint_library()
    vehicle_bp = bp_lib.filter("model3")[0]
    spawn_points = world.get_map().get_spawn_points()

    actors = []
    state = {"surface": None}
    camera = None
    try:
        vehicle = world.spawn_actor(vehicle_bp, spawn_points[0])
        actors.append(vehicle)
        vehicle.set_autopilot(True)

        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(IM_WIDTH))
        cam_bp.set_attribute("image_size_y", str(IM_HEIGHT))
        cam_bp.set_attribute("fov", "100")

        cam_transform = carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation(pitch=-15.0))
        camera = world.spawn_actor(cam_bp, cam_transform, attach_to=vehicle)
        actors.append(camera)
        camera.listen(lambda img: process_img(img, state))

        print("Camera view running. Press ESC or close window to quit.")
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    running = False
            if state["surface"] is not None:
                display.blit(state["surface"], (0, 0))
                pygame.display.flip()
            clock.tick(30)
    finally:
        if camera is not None:
            camera.stop()
        for a in reversed(actors):
            try:
                a.destroy()
            except Exception:
                pass
        pygame.quit()
        print("Cleaned up camera and vehicle.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
