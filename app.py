# streamlit_railkavach_app.py
# Simple Streamlit frontend for RailKavach YOLOv5 model (inference + optional training)
# Save this file and run: streamlit run streamlit_railkavach_app.py

import sys
import io
import os
from pathlib import Path

import streamlit as st
import torch
import numpy as np
import cv2
from PIL import Image
import pandas as pd

# Optional: if you have a local yolov5 folder next to this script, uncomment:
# sys.path.append(str(Path(__file__).parent / 'yolov5'))

# Use st.cache_resource for model loading so it persists between interactions
@st.cache_resource
def load_model(weights_path: str, device: str = 'cpu'):
    # Choose device
    if device == 'cuda' and not torch.cuda.is_available():
        st.warning('CUDA requested but not available — using CPU instead.')
        device = 'cpu'

    # Load model via torch.hub (will download/clone ultralytics/yolov5 if not cached)
    model = torch.hub.load('ultralytics/yolov5', 'custom', path=weights_path, force_reload=False)

    # Move to device if possible
    try:
        model.to(device)
    except Exception:
        pass

    return model


def run_inference(model, img, conf_thres=0.25, iou_thres=0.45):
    # Set thresholds
    model.conf = float(conf_thres)
    model.iou = float(iou_thres)

    # Accept PIL Image, NumPy array, or path
    results = model(img)
    return results


def annotate_results(results):
    # Render draws boxes on results.ims (RGB numpy arrays)
    results.render()
    imgs = []
    for im in results.ims:
        # Convert to image for display / download
        img = Image.fromarray(im.astype('uint8'), 'RGB')
        imgs.append(img)
    return imgs


def results_to_dataframe(results):
    try:
        df = results.pandas().xyxy[0]
    except Exception:
        df = pd.DataFrame()
    return df


st.set_page_config(page_title='RailKavach — YOLOv5 demo', layout='centered')
st.title('RailKavach — YOLOv5 Streamlit Frontend')
st.write('Simple GUI to run inference (and optionally training) for your RailKavach model.')

# Sidebar: model and settings
st.sidebar.header('Model & device')
weights_default = 'runs/train/RailKavachModel/weights/best.pt'
weights_path = st.sidebar.text_input('Weights path', value=weights_default)
use_cuda = st.sidebar.checkbox('Use CUDA (GPU)', value=False)
device = 'cuda' if use_cuda else 'cpu'

st.sidebar.markdown('---')
st.sidebar.header('Inference thresholds')
conf_thres = st.sidebar.slider('Confidence threshold', 0.0, 1.0, 0.25, 0.01)
iou_thres = st.sidebar.slider('NMS IoU threshold', 0.0, 1.0, 0.45, 0.01)

# Load model area
if st.sidebar.button('Load model'):
    if not Path(weights_path).exists():
        st.sidebar.error(f"Weights not found at: {weights_path}")
    else:
        with st.spinner('Loading model...'):
            model = load_model(weights_path, device)
        st.sidebar.success('Model loaded — ready for inference')
        st.session_state['model_loaded'] = True
        st.session_state['model_path'] = weights_path

# Keep track if model already loaded in session state
if 'model_loaded' not in st.session_state:
    st.session_state['model_loaded'] = False

# Allow upload of an image
st.header('Run inference on an image')
uploaded_file = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png'])

col1, col2 = st.columns([1, 1])
with col1:
    st.subheader('Input')
    if uploaded_file is not None:
        input_image = Image.open(uploaded_file).convert('RGB')
        st.image(input_image, caption='Uploaded image', use_column_width=True)
    else:
        st.info('Upload an image to run detection')

with col2:
    st.subheader('Controls')
    if st.button('Run inference'):
        # Load model if not loaded
        if not st.session_state['model_loaded']:
            if not Path(weights_path).exists():
                st.error('Model weights not found. Please set the correct weights path in the sidebar and click Load model.')
            else:
                with st.spinner('Loading model...'):
                    model = load_model(weights_path, device)
                st.session_state['model_loaded'] = True
                st.session_state['model_path'] = weights_path

        # If still no image, abort
        if uploaded_file is None:
            st.error('No image uploaded.')
        else:
            model = load_model(st.session_state['model_path'], device)
            # Run inference
            with st.spinner('Running inference...'):
                results = run_inference(model, np.array(input_image), conf_thres=conf_thres, iou_thres=iou_thres)

            # Show detections table
            df = results_to_dataframe(results)
            if not df.empty:
                st.subheader('Detections')
                st.dataframe(df)
            else:
                st.info('No detections — try lowering the confidence threshold')

            # Annotate and display
            imgs = annotate_results(results)
            if imgs:
                annotated = imgs[0]
                st.subheader('Annotated')
                st.image(annotated, use_column_width=True)

                # Provide download button
                buf = io.BytesIO()
                annotated.save(buf, format='PNG')
                byte_im = buf.getvalue()
                st.download_button('Download annotated image', data=byte_im, file_name='annotated.png', mime='image/png')

# Optional: batch inference on a folder (local path)
st.header('Batch inference (local folder)')
folder_path = st.text_input('Local folder with images (optional)', value='')
if st.button('Run batch inference'):
    if folder_path == '':
        st.error('Provide a local folder path containing images.')
    else:
        p = Path(folder_path)
        if not p.exists() or not p.is_dir():
            st.error('Folder path invalid')
        else:
            # Ensure model loaded
            if not st.session_state['model_loaded']:
                if not Path(weights_path).exists():
                    st.error('Model weights not found. Please set the correct weights path in the sidebar and click Load model.')
                else:
                    with st.spinner('Loading model...'):
                        model = load_model(weights_path, device)
                    st.session_state['model_loaded'] = True
                    st.session_state['model_path'] = weights_path
            model = load_model(st.session_state['model_path'], device)
            images = list(p.glob('*'))
            out_dir = p / 'railkavach_outputs'
            out_dir.mkdir(exist_ok=True)
            count = 0
            for f in images:
                if f.suffix.lower() not in ('.jpg', '.jpeg', '.png'):
                    continue
                img = np.array(Image.open(f).convert('RGB'))
                results = run_inference(model, img, conf_thres=conf_thres, iou_thres=iou_thres)
                imgs = annotate_results(results)
                if imgs:
                    imgs[0].save(out_dir / f.name)
                    count += 1
            st.success(f'Batch complete. Annotated images saved to: {out_dir} ({count} images)')

# Optional: Training (warning)
st.header('(Optional) Start training — use with caution')
with st.expander('Training options and start'):
    st.write('Training YOLOv5 from Streamlit is possible but can be very slow on CPU and will block the app while running. Use only if you understand the consequences.')
    train_weights = st.text_input('Initial weights (e.g., yolov5s.pt or empty for random init)', value='yolov5s.pt')
    data_yaml = st.text_input('Path to data.yaml', value=str(Path.cwd() / 'data.yaml'))
    epochs = st.number_input('Epochs', value=20, min_value=1)
    train_batch = st.number_input('Batch size', value=16, min_value=1)
    imgsz = st.number_input('Image size', value=640, min_value=32)

    if st.button('Start training'):
        try:
            from yolov5.train import run as train_run
        except Exception as e:
            st.error('Could not import yolov5.train. Make sure the yolov5 repo is available (either in torch.hub or cloned locally).')
            st.stop()

        if not Path(data_yaml).exists():
            st.error('data.yaml not found at the path you provided')
        else:
            with st.spinner('Training... (this will block the app until finished)'):
                # Call the same run(...) you used in your training script
                try:
                    train_run(
                        weights=train_weights,
                        data=data_yaml,
                        epochs=int(epochs),
                        batch_size=int(train_batch),
                        imgsz=int(imgsz),
                        project='runs/train',
                        name='RailKavachModel_streamlit',
                        exist_ok=True,
                        device=device,
                    )
                except Exception as e:
                    st.error(f'Training failed: {e}')
                else:
                    st.success('Training finished — check runs/train/RailKavachModel_streamlit')

st.markdown('---')
st.caption('This Streamlit app uses torch.hub to load the ultralytics/yolov5 repository. For production or reproducible results, consider using a local clone of the repo and importing modules directly.')
