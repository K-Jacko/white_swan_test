# Character Face Recognition in Video

This project detects and recognises known characters in images and video using
DeepFace, FaceNet512, RetinaFace, OpenCV and cosine-distance matching.

The system builds a reference database from labelled character images. It then
detects faces in new frames, generates an embedding for each face and compares
that embedding against the stored reference embeddings.

Faces whose best match exceeds the configured threshold are classified as
`Unknown` and are not drawn in the output video.

## Features

- Builds a reference embedding database from labelled image folders
- Supports multiple reference images per character
- Allows manual face selection when a reference image contains multiple faces
- Detects multiple faces in test images and videos
- Matches faces using FaceNet512 embeddings and cosine distance
- Rejects weak matches using a configurable recognition threshold
- Draws labels and bounding boxes around recognised characters
- Processes every Nth video frame to reduce inference time
- Displays processing progress in the terminal

## Development Approach

Rather than implementing the entire face recognition pipeline at once, the project was developed incrementally. The goal was to understand each library and concept individually before integrating them into a complete solution. This approach made debugging easier, encouraged a deeper understanding of the underlying technologies, and ensured that each stage was working correctly before moving on to the next.

The project was developed in the following stages:

### 1. Python and OpenCV Fundamentals

The project began by learning the core OpenCV workflow and how to manipulate images and videos using Python.

This included:

- Reading and writing images.
- Reading and writing video files.
- Processing videos frame-by-frame.
- Drawing bounding boxes and text onto images.

### 2. Understanding NumPy

As OpenCV represents images as NumPy arrays, the next stage focused on understanding how images are stored and manipulated.

Topics explored included:

- How images are represented as arrays.
- Accessing individual pixel values.
- Cropping images using array slicing.
- Understanding image dimensions and colour channels.

### 3. Learning DeepFace

Once image processing fundamentals were understood, DeepFace was introduced for facial recognition.

This stage involved learning how to:

- Detect faces within an image.
- Generate facial embeddings using FaceNet512.
- Understand why embeddings represent facial features rather than image data.
- Interpret metadata returned by DeepFace, including facial bounding boxes and detection confidence.

### 4. Building the Reference Database

With facial embeddings understood, a reusable reference database was created.

This involved:

- Generating embeddings from labelled reference images.
- Organising embeddings by character.
- Storing embeddings as JSON so they could be reused without rebuilding the database on every execution.

### 5. Implementing Face Recognition

The next stage focused on recognising unknown faces.

This consisted of:

- Comparing detected embeddings against the stored reference embeddings.
- Using cosine distance as the similarity metric.
- Introducing a configurable recognition threshold to reject uncertain matches and classify them as `Unknown`.

### 6. Applying Recognition to Video

After validating recognition on individual images, the same pipeline was extended to video processing.

This stage included:

- Reading videos frame-by-frame.
- Detecting multiple faces within each frame.
- Recognising known characters.
- Drawing bounding boxes and labels onto recognised faces.
- Producing a processed output video.

### 7. Performance Optimisation

Finally, the performance of the application was analysed.

The primary bottleneck was identified as DeepFace inference (RetinaFace face detection and FaceNet512 embedding generation). To reduce execution time, the application was modified to perform inference every fifth frame rather than every frame.

This optimisation reduced the number of expensive inference operations while maintaining the original output frame rate.

Future improvements identified during development include:

- GPU acceleration for neural network inference.
- Face tracking between processed frames.
- Downscaling frames before inference.
- Benchmarking alternative detector backends such as OpenCV or SSD.

---

Throughout development, each stage was implemented and verified independently before being integrated into the next stage. This incremental approach improved reliability, simplified debugging, and ensured that each library and algorithm was understood before becoming part of the complete face recognition pipeline.