# Launches a low-latency live viewer for the Pi's HDMI capture card ("USB Video")
# positioned on the left half of a 3440x1440 ultrawide monitor (16:9 aspect ratio).
# Keep this position after wall calibration. Recalibrate after moving or resizing.
# Controls: 'f' toggles fullscreen, 'q' or close window exits.

$argsList = @(
    '-hide_banner'
    '-loglevel', 'warning'
    '-f', 'dshow'
    '-vcodec', 'mjpeg'
    '-video_size', '1280x720'
    '-framerate', '60'
    '-rtbufsize', '100M'
    '-fflags', 'nobuffer'
    '-flags', 'low_delay'
    '-framedrop'
    '-an'
    '-noborder'
    '-alwaysontop'
    '-left', '150'
    '-top', '644'
    '-x', '1280'
    '-y', '720'
    '-window_title', 'Pi HDMI Capture (1280x720)'
    '-i', 'video=USB Video'
)

& ffplay @argsList
