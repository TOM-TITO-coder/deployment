# Array of detection results for one camera frame.
#
# The header stamp matches the original image timestamp.
# Use frame_id to correlate with the source image topic.

std_msgs/Header header        # stamp + frame_id of the source image
Detection[]     detections    # list of detected plants
float32         inference_ms  # inference latency in milliseconds
int32           n_detections  # total number of detections
