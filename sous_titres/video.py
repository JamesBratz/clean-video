"""Lecture / écriture vidéo en mémoire via ffmpeg (pas de fichiers intermédiaires)."""
import json
import subprocess

import numpy as np


def sonder(chemin):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(chemin)],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    v = next(s for s in d["streams"] if s["codec_type"] == "video")
    num, den = v.get("avg_frame_rate", "30/1").split("/")
    fps = float(num) / float(den) if float(den) else 30.0
    rot = 0
    for sd in v.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    w, h = int(v["width"]), int(v["height"])
    if abs(rot) in (90, 270):
        w, h = h, w
    return {"largeur": w, "hauteur": h, "fps": fps, "duree": float(d["format"].get("duration", 0)),
            "audio": any(s["codec_type"] == "audio" for s in d["streams"])}


def lire(chemin, info):
    """Renvoie toutes les images en BGR uint8 [N, H, W, 3]."""
    w, h = info["largeur"], info["hauteur"]
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", str(chemin), "-f", "rawvideo", "-pix_fmt", "bgr24",
           "-fps_mode", "passthrough", "-"]
    estim = int(info["duree"] * info["fps"] * 1.05) + 16
    images = np.empty((estim, h, w, 3), np.uint8)
    taille = h * w * 3
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=taille * 4)
    n = 0
    while True:
        if n == len(images):
            images = np.concatenate([images, np.empty((len(images) // 2 + 1, h, w, 3), np.uint8)])
        vue = memoryview(images[n]).cast("B")
        lu = 0
        while lu < taille:
            k = p.stdout.readinto(vue[lu:])
            if not k:
                break
            lu += k
        if lu < taille:
            break
        n += 1
    if p.wait() != 0 and n == 0:
        raise RuntimeError("lecture ffmpeg impossible : " + p.stderr.read().decode(errors="ignore")[-800:])
    return images[:n]


def ecrire(images, chemin, info, source_audio=None, qualite=17):
    """Encode [N, H, W, 3] BGR en H.264 (NVENC sur carte NVIDIA, AMF sur carte AMD, sinon x264) et recopie l'audio
    sans réencodage. Un encodeur absent échoue dès son ouverture et l'on passe au suivant."""
    n, h, w, _ = images.shape
    fps = f"{info['fps']:.6f}"
    base = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", fps, "-i", "-"]
    if source_audio and info.get("audio"):
        base += ["-i", str(source_audio), "-map", "0:v", "-map", "1:a", "-c:a", "copy"]
    q = str(qualite)
    for codec in (["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", q, "-b:v", "0"],
                  ["-c:v", "h264_amf", "-usage", "transcoding", "-quality", "quality", "-rc", "cqp",
                   "-qp_i", q, "-qp_p", q, "-qp_b", q],
                  ["-c:v", "libx264", "-preset", "medium", "-crf", str(max(qualite - 2, 12))]):
        cmd = base + codec + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(chemin)]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for k in range(0, n, 32):
                p.stdin.write(np.ascontiguousarray(images[k:k + 32]).tobytes())
            p.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        if p.wait() == 0:
            return codec[1]
    raise RuntimeError("encodage ffmpeg impossible : " + p.stderr.read().decode(errors="ignore")[-800:])
