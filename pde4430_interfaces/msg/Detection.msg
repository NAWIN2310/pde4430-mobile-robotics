# One detected object or landmark.
# Coordinates are in the frame named by the enclosing DetectionArray header
# (base_footprint from object_detector, odom from world_model).

string label           # large_sphere | small_sphere | cylinder | strip
bool reliable          # false if the blob is cut off by the image edge (estimate is rough)

float32 x              # object centre (strip: strip centre), metres
float32 y
float32 yaw            # strip only: direction of the strip's long axis (rad); world_model: bay normal

float32 range          # horizontal distance from the camera (detector only)
float32 bearing        # horizontal bearing from the camera, rad, +ve left (detector only)
float32 area_fraction  # fraction of the image covered by the blob (detector only)

builtin_interfaces/Time last_seen   # world_model only: time of the last accepted observation
