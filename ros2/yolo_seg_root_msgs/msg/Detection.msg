# Single detection result for one plant instance.
#
# Fields:
#   class_id    — integer class (0=CropSmall, 1=CropLarge, 2=WeedSmall, 3=WeedLarge)
#   class_name  — human-readable label
#   confidence  — detection confidence [0.0, 1.0]
#   box_x1/y1   — top-left bounding box corner (pixels, original image)
#   box_x2/y2   — bottom-right bounding box corner
#   root_x/y    — predicted root/stem point (pixels, original image)
#   has_root    — true if root point was successfully decoded

int32    class_id
string   class_name
float32  confidence
int32    box_x1
int32    box_y1
int32    box_x2
int32    box_y2
float32  root_x
float32  root_y
bool     has_root
