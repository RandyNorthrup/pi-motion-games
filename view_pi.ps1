# Launches a low-latency live viewer for the Pi 2 HDMI capture card ("USB Video")
# positioned on the left half of a 3440x1440 ultrawide monitor (16:9 aspect ratio).
# Controls: drag/resize normally, 'f' toggles fullscreen, 'q' or close window exits.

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
    '-left', '0'
    '-top', '180'
    '-x', '1720'
    '-y', '968'
    '-window_title', 'Pi 2 HDMI Capture (1280x720)'
    '-i', 'video=USB Video'
)

& ffplay @argsList
