import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import os

# Configuration de la page
st.set_page_config(page_title="Hand Gesture Anticipation (GRU)", layout="wide")

st.title("🤖 Anticipation de Gestes avec CNN-GRU")
st.markdown("""
Cette interface utilise un **GRU** pour prédire la 5ème image d'une séquence à partir des 4 premières.
""")

# --- CHARGEMENT DES MODÈLES ---
@st.cache_resource
def load_models():
    # Remplace par tes vrais chemins de fichiers .h5
    feature_extractor = load_model('feature_extractor_mobilenet.h5')
    gru_model = load_model('model_gru_anticipation.h5')
    # On récupère la dernière couche (classifieur) du modèle complet
    full_model = load_model('full_model_cnn.h5')
    classifier_layer = full_model.layers[-1]
    return feature_extractor, gru_model, classifier_layer

try:
    cnn_feat, gru_pred, classifier = load_models()
    st.success("Modèles chargés avec succès !")
except Exception as e:
    st.error(f"Erreur de chargement des modèles : {e}")
    st.stop()

# --- INTERFACE DE TÉLÉCHARGEMENT ---
st.sidebar.header("Paramètres")
uploaded_files = st.sidebar.file_uploader("Chargez 4 images consécutives", 
                                        type=['jpg', 'jpeg', 'png'], 
                                        accept_multiple_files=True)

if uploaded_files:
    if len(uploaded_files) != 4:
        st.warning("Veuillez sélectionner exactement 4 images.")
    else:
        # Tri des fichiers par nom pour respecter l'ordre temporel
        uploaded_files.sort(key=lambda x: x.name)
        
        cols = st.columns(4)
        latent_sequence = []
        
        # Prétraitement et Affichage
        for i, file in enumerate(uploaded_files):
            # Lecture de l'image
            file_bytes = np.asarray(bytearray(file.read()), dtype=np.uint8)
            img = cv2.imdecode(file_bytes, 1)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Affichage dans l'interface
            cols[i].image(img_rgb, caption=f"Image {i+1}", use_column_width=True)
            
            # Extraction Feature CNN
            img_resized = cv2.resize(img, (224, 224)) / 255.0
            latent_vec = cnn_feat.predict(np.expand_dims(img_resized, axis=0), verbose=0)
            latent_sequence.append(latent_vec[0])

        # --- PRÉDICTION GRU ---
        if st.button("Prédire l'image suivante (t+1)"):
            with st.spinner('Le GRU analyse la dynamique...'):
                X_input = np.expand_dims(np.array(latent_sequence), axis=0)
                
                # 1. Prédire le vecteur futur
                pred_latent = gru_pred.predict(X_input, verbose=0)
                
                # 2. Classer ce vecteur
                probs = classifier(pred_latent)
                target_class = np.argmax(probs, axis=1)[0]
                confidence = np.max(probs)

            # --- AFFICHAGE DU RÉSULTAT ---
            st.divider()
            res_col1, res_col2 = st.columns(2)
            
            res_col1.metric("Geste Anticipé", f"Classe {target_class}")
            res_col2.metric("Confiance", f"{confidence:.2%}")
            
            st.info(f"Le modèle GRU prévoit que le prochain mouvement sera une **Classe {target_class}**.")
