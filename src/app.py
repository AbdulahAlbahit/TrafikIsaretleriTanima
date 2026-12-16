import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path
import tempfile
import time

st.set_page_config(page_title="Trafik İşareti Tespit ve Tanıma Sistemi", layout="wide")

st.title("🚦 İki Aşamalı Trafik İşareti Tespit ve Tanıma Sistemi (OpenVINO)")
st.markdown("1. Aşama: **YOLOv8m Dedektör (OpenVINO)** | 2. Aşama: **YOLOv8s-cls Sınıflandırıcı (43 Sınıf)**")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

DET_MODEL_PATH = MODELS_DIR / "detector_best_openvino_model"
CLS_MODEL_PATH = MODELS_DIR / "classifier_best_openvino_model"

@st.cache_resource
def modelleri_yukle():
    detector = YOLO(str(DET_MODEL_PATH), task="detect")
    classifier = YOLO(str(CLS_MODEL_PATH), task="classify")
    
    # OpenVINO dynamic shape derlemesini açılışta bir kez yap (Warm-up)
    dummy_det = np.zeros((800, 800, 3), dtype=np.uint8)
    dummy_cls = np.zeros((96, 96, 3), dtype=np.uint8)
    detector.predict(source=dummy_det, imgsz=800, verbose=False)
    classifier.predict(source=dummy_cls, imgsz=96, verbose=False)
    
    return detector, classifier

try:
    with st.spinner("OpenVINO modelleri hazırlanıyor..."):
        detector, classifier = modelleri_yukle()
except Exception as e:
    st.error(
        f"OpenVINO model klasörleri yüklenemedi. Önce 'src/export_openvino.py' dosyasını çalıştırıp "
        f"'{MODELS_DIR}' içinde OpenVINO klasörlerinin oluştuğundan emin olun.\n\nHata: {e}"
    )
    st.stop()

# Yan Menü Ayarları
st.sidebar.header("⚙️ Model Parametreleri")
det_conf = st.sidebar.slider("1. Aşama: Tespit (Dedektör) Eşiği", 0.15, 0.90, 0.30, 0.05)
cls_conf = st.sidebar.slider("2. Aşama: Sınıflandırma Eşiği", 0.20, 0.99, 0.45, 0.05)
padding_orani = st.sidebar.slider("Kırpma Kenar Payı (Padding %)", 0, 25, 5, 5) / 100.0

st.sidebar.header("⚡ Performans ve Video Ayarları")
foto_imgsz = st.sidebar.selectbox("Fotoğraf Analiz Çözünürlüğü", [640, 800, 1024], index=1)
video_imgsz = st.sidebar.selectbox("Video Analiz Çözünürlüğü", [640, 800, 1024], index=0)
kare_atlama = st.sidebar.slider("Video Kare Atlama (Her X karede bir analiz)", 1, 8, 3, 1)
oynatma_hizi = st.sidebar.selectbox("Video Oynatma Hızı", ["1.0x (Normal Hız)", "0.5x (Ağır Çekim)", "Maksimum Hız"], index=0)

def tespit_yap(bgr_image, analiz_boyutu, d_conf, c_conf, pad_oran):
    """Koordinatları ve sınıf etiketlerini OpenVINO modelleriyle hesaplar."""
    h, w, _ = bgr_image.shape
    sonuc_kutulari = []

    det_results = detector.predict(
        source=bgr_image, imgsz=analiz_boyutu, conf=d_conf, iou=0.45, verbose=False
    )[0]

    for box in det_results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        det_score = float(box.conf[0])

        box_w, box_h = x2 - x1, y2 - y1
        pad_x = int(box_w * pad_oran)
        pad_y = int(box_h * pad_oran)

        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

        crop = bgr_image[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        cls_results = classifier.predict(source=crop, imgsz=96, verbose=False)[0]
        top1_idx = int(cls_results.probs.top1)
        top1_score = float(cls_results.probs.top1conf)
        sinif_adi = classifier.names[top1_idx].replace("km-s", "km/s")

        if top1_score >= c_conf:
            sonuc_kutulari.append({
                "coords": (x1, y1, x2, y2),
                "etiket": f"{sinif_adi} (%{top1_score*100:.1f})",
                "sinif": sinif_adi,
                "cls_guven": f"%{top1_score*100:.1f}",
                "det_guven": f"%{det_score*100:.1f}",
                "durum": "onayli"
            })
        else:
            sonuc_kutulari.append({
                "coords": (x1, y1, x2, y2),
                "etiket": f"Elenen: {sinif_adi} (Det:%{det_score*100:.0f} | Cls:%{top1_score*100:.0f})",
                "sinif": sinif_adi,
                "cls_guven": f"%{top1_score*100:.1f}",
                "det_guven": f"%{det_score*100:.1f}",
                "durum": "elenen"
            })

    return sonuc_kutulari

@st.cache_data(show_spinner=False)
def foto_analiz_onbellekli(img_bytes, analiz_boyutu, d_conf, c_conf, pad_oran):
    nparr = np.frombuffer(img_bytes, np.uint8)
    bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    kutular = tespit_yap(bgr_img, analiz_boyutu, d_conf, c_conf, pad_oran)
    return bgr_img, kutular

def kutulari_ciz(bgr_image, kutular):
    cizimli = bgr_image.copy()
    for item in kutular:
        x1, y1, x2, y2 = item["coords"]
        etiket = item["etiket"]
        renk = (0, 200, 0) if item.get("durum") == "onayli" else (0, 0, 255)
        cv2.rectangle(cizimli, (x1, y1), (x2, y2), renk, 2)
        (tw, th), _ = cv2.getTextSize(etiket, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        cv2.rectangle(cizimli, (x1, max(0, y1 - th - 10)), (x1 + tw + 6, y1), renk, -1)
        cv2.putText(cizimli, etiket, (x1 + 3, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2)
    return cizimli

# Dosya Yükleme Alanı
dosya_turu = st.radio("Test Türü Seçin:", ["Fotoğraf Yükle", "Video Yükle"], horizontal=True)

if dosya_turu == "Fotoğraf Yükle":
    yuklenen_foto = st.file_uploader("Bir yol fotoğrafı seçin (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if yuklenen_foto is not None:
        img_bytes = yuklenen_foto.getvalue()

        with st.spinner("Analiz ediliyor..."):
            bgr_img, kutular = foto_analiz_onbellekli(
                img_bytes, foto_imgsz, det_conf, cls_conf, padding_orani
            )
            sonuc_bgr = kutulari_ciz(bgr_img, kutular)

            h, w, _ = sonuc_bgr.shape
            if w > 1280:
                oran = 1280 / w
                sonuc_bgr = cv2.resize(sonuc_bgr, (1280, int(h * oran)))

            sonuc_rgb = cv2.cvtColor(sonuc_bgr, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(sonuc_rgb, caption="Tespit ve Sınıflandırma Sonucu", use_container_width=True)
        with col2:
            st.subheader("Tespit Edilen İşaretler")
            if kutular:
                tablo = [
                    {
                        "Durum": "✅ Onaylı" if k.get("durum") == "onayli" else "⚠️ Eşik Altı",
                        "Trafik İşareti": k["sinif"],
                        "Sınıf Güveni": k["cls_guven"],
                        "Tespit Güveni": k["det_guven"]
                    }
                    for k in kutular
                ]
                st.dataframe(tablo, use_container_width=True)
            else:
                st.info("Belirlenen eşik değerlerinde trafik işareti bulunamadı.")

else:
    yuklenen_video = st.file_uploader("Bir sürüş videosu seçin (MP4, AVI, MOV)", type=["mp4", "avi", "mov"])
    if yuklenen_video is not None:
        # Yeni video yüklendiğinde geçici dosyaya kaydet ve oynatma durumunu sıfırla
        if st.session_state.get("aktif_video_adi") != yuklenen_video.name:
            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(yuklenen_video.getvalue())
            tfile.flush()
            st.session_state["aktif_video_adi"] = yuklenen_video.name
            st.session_state["aktif_video_yolu"] = tfile.name
            st.session_state["kare_no"] = 0
            st.session_state["video_oynuyor"] = True
            st.session_state["son_kutular"] = []

        cap = cv2.VideoCapture(st.session_state["aktif_video_yolu"])
        toplam_kare = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or video_fps <= 1 or video_fps > 120:
            video_fps = 30.0

        # Kontrol Butonları (Oynat / Duraklat / Başa Sar)
        btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 4])
        with btn_col1:
            if st.session_state["video_oynuyor"]:
                if st.button("⏸️ Duraklat", use_container_width=True):
                    st.session_state["video_oynuyor"] = False
                    st.rerun()
            else:
                if st.button("▶️ Devam Et", use_container_width=True):
                    if st.session_state["kare_no"] >= toplam_kare - 1:
                        st.session_state["kare_no"] = 0
                    st.session_state["video_oynuyor"] = True
                    st.rerun()
        with btn_col2:
            if st.button("⏮️ Başa Sar", use_container_width=True):
                st.session_state["kare_no"] = 0
                st.session_state["son_kutular"] = []
                st.session_state["video_oynuyor"] = False
                st.rerun()

        # Duraklatıldığında kareler arasında gezinme çubuğu
        if not st.session_state["video_oynuyor"]:
            secilen_kare = st.slider(
                "Kare Seçici (İncelemek istediğiniz ana kaydırın)",
                0,
                toplam_kare - 1,
                min(st.session_state["kare_no"], toplam_kare - 1)
            )
            st.session_state["kare_no"] = secilen_kare

        vid_col, info_col = st.columns([2, 1])
        with vid_col:
            st_frame = st.empty()
            st_progress = st.empty()
        with info_col:
            st.subheader("Anlık Tespitler")
            st_tablo = st.empty()

        # Gerçek zamanlı kare süresi hesabı
        if oynatma_hizi == "1.0x (Normal Hız)":
            hedef_sure = 1.0 / video_fps
        elif oynatma_hizi == "0.5x (Ağır Çekim)":
            hedef_sure = 2.0 / video_fps
        else:
            hedef_sure = 0.0

        cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state["kare_no"])

        if st.session_state["video_oynuyor"]:
            while cap.isOpened() and st.session_state["video_oynuyor"]:
                baslangic = time.time()
                ret, frame = cap.read()
                if not ret:
                    st.session_state["video_oynuyor"] = False
                    break

                mevcut_kare = st.session_state["kare_no"]

                if mevcut_kare % kare_atlama == 0 or not st.session_state["son_kutular"]:
                    st.session_state["son_kutular"] = tespit_yap(
                        frame, video_imgsz, det_conf, cls_conf, padding_orani
                    )

                islenmis_kare = kutulari_ciz(frame, st.session_state["son_kutular"])
                h, w, _ = islenmis_kare.shape
                if w > 850:
                    oran = 850 / w
                    islenmis_kare = cv2.resize(islenmis_kare, (850, int(h * oran)))

                st_frame.image(cv2.cvtColor(islenmis_kare, cv2.COLOR_BGR2RGB), use_container_width=True)
                st_progress.caption(f"Kare: {mevcut_kare + 1} / {toplam_kare} | Süre: {mevcut_kare / video_fps:.1f} sn")

                # Sağ tarafta anlık tespit tablosunu güncelle
                kutular = st.session_state["son_kutular"]
                if kutular:
                    st_tablo.dataframe(
                        [{"İşaret": k["sinif"], "Sınıf Güveni": k["cls_guven"]} for k in kutular if k.get("durum") == "onayli"],
                        use_container_width=True
                    )
                else:
                    st_tablo.info("Bu karede onaylı işaret yok.")

                st.session_state["kare_no"] = mevcut_kare + 1

                # Normal hızda oynatmak için kalan süreyi bekle
                gecen_sure = time.time() - baslangic
                if hedef_sure > gecen_sure:
                    time.sleep(hedef_sure - gecen_sure)
        else:
            # Duraklatılmış mod: Seçili kareyi analiz et ve ekranda sabit tut
            ret, frame = cap.read()
            if ret:
                kutular = tespit_yap(frame, video_imgsz, det_conf, cls_conf, padding_orani)
                st.session_state["son_kutular"] = kutular
                islenmis_kare = kutulari_ciz(frame, kutular)
                h, w, _ = islenmis_kare.shape
                if w > 850:
                    oran = 850 / w
                    islenmis_kare = cv2.resize(islenmis_kare, (850, int(h * oran)))

                st_frame.image(cv2.cvtColor(islenmis_kare, cv2.COLOR_BGR2RGB), use_container_width=True)
                st_progress.caption(
                    f"⏸️ DURAKLATILDI — Kare: {st.session_state['kare_no'] + 1} / {toplam_kare} "
                    f"| Süre: {st.session_state['kare_no'] / video_fps:.1f} sn"
                )
                if kutular:
                    st_tablo.dataframe(
                        [
                            {
                                "Durum": "✅ Onaylı" if k.get("durum") == "onayli" else "⚠️ Eşik Altı",
                                "Trafik İşareti": k["sinif"],
                                "Sınıf Güveni": k["cls_guven"],
                                "Tespit Güveni": k["det_guven"]
                            }
                            for k in kutular
                        ],
                        use_container_width=True
                    )
                else:
                    st_tablo.info("Bu karede tespit edilen işaret yok.")

        cap.release()