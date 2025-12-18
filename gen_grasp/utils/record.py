import cv2
import numpy as np

class VideoRecorder:
    def __init__(self, file_name: str, frame_size: tuple, fps: int = 30):
        """
        Initializes a VideoRecorder object.

        Args:
            file_name (str): The name of the output video file.
            frame_size (tuple): The size of each frame in the video (width, height).
            fps (int, optional): The frames per second of the video. Defaults to 30.
        """
        self.file_name = file_name
        self.frame_size = frame_size
        self.fps = fps
        self.fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Try different codecs if this doesn't work
        self.out = cv2.VideoWriter(self.file_name, self.fourcc, self.fps, self.frame_size, True)
        print(f"VideoRecorder initialized: {self.frame_size}, {self.fps}")

    def add_frame(self, frame: np.ndarray):
        """
        Adds a frame to the video.

        Args:
            frame (np.ndarray): The frame to be added to the video.
        """
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        self.out.write(frame_bgr)

    def release(self):
        """
        Releases the VideoRecorder and saves the video.
        """
        self.out.release()
        print(f"Releasing VideoRecorder and save the video: {self.file_name}!\n")

import cv2
import numpy as np

# Create a simple video writer with a known working codec
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('test_output.mp4', fourcc, 20.0, (640, 480))

# Write 100 simple frames
for i in range(100):
    frame = np.random.randint(0, 255, (480, 640, 3)).astype('uint8')  # Random noise frame
    out.write(frame)

out.release()  # Make sure to release!
