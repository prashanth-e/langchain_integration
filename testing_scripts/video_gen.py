from gtts import gTTS
from moviepy import *
from PIL import Image, ImageDraw, ImageFont
from moviepy import TextClip, concatenate_videoclips
from moviepy import *

# Story slides as text lines
slides = [
    "Ananganaga oka Raju...",
    "...aa Raju ki 7 sons unaaru.",
    "Prathi roju Raju pillalu kalisi adbhutamaina charithra rachistaru.",
    "Aayana pillalu oka thana thana gunnalu kalipukoni, oka kutumbam laaga balamga untaaru.",
    "Raju pillalu okkate thaanu, kalisi oka balam...",
    "Ippudu ee kathalo, mana hero laanti Raju pillalu kuda oka divya shakti pondataru.",
    "Mana kathalo Raju pillalu andharu kuda snehitulu, sahayakulu.",
    "Idi kathalo anandam, sahayam, paripoornatha kalipi undi.",
    "Ananganaga oka Raju... Aayana pillalu 7 sons untaaru... Katha ippudu modalavutondi."
]

clips = []

# Settings
duration_per_slide = 4  # seconds
video_size = (1280, 720)
bg_color = 'navy'
text_color = 'white'
font_size = 50
font = 'Arial-Bold'  # change if font not available

for line in slides:
    txt_clip = TextClip(line, fontsize=font_size, color=text_color, size=video_size, method='caption')
    txt_clip = txt_clip.set_duration(duration_per_slide).on_color(size=video_size, color=bg_color, pos='center')
    clips.append(txt_clip)

# Concatenate all clips into one video
final_video = concatenate_videoclips(clips, method="compose")

# Export video
final_video.write_videofile("raju_story_video.mp4", fps=24)


"""
# 1. Your script/text
text = "Solar panels convert sunlight into electricity using the photovoltaic effect."

# 2. Convert text to speech
tts = gTTS(text)
tts.save("audio.mp3")

# 3. Create a basic image for the video
img = Image.new('RGB', (1280, 720), color=(73, 109, 137))
d = ImageDraw.Draw(img)
font = ImageFont.load_default()
d.text((100, 300), text, font=font, fill=(255, 255, 0))
img.save("frame.png")

# 4. Create a video using the image and audio
audio = AudioFileClip("audio.mp3")
clip = ImageClip("frame.png").with_duration(audio.duration)
clip = clip.with_audio(audio)
clip.write_videofile("output_video.mp4", fps=24)
"""