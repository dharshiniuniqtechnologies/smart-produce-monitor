import streamlit as tf
from main import CloudVisionClient
from PIL import Image
import io
import base64  # Added missing import to fix NameError during decoding

# 1. Page Configuration
tf.set_page_config(
    page_title="Smart Produce Monitor",
    page_icon="🍎",
    layout="wide"
)

tf.title("🍏 Smart Produce Inventory & Quality Dashboard")
tf.markdown("Powered by **Meta SAM 3 (Segment Anything Model 3)** Open-Vocabulary Cloud Engine.")
tf.divider()

# 2. Left Column: Control Panel | Right Column: Live Analysis
col1, col2 = tf.columns([1, 2])

with col1:
    tf.header("📸 Control & Upload Panel")
    
    # ADDED FEATURE: Added drop-down selector back so fruit_choice is explicitly defined
    fruit_choice = tf.selectbox(
        "Select Target Produce Category:",
        ["apples", "bananas", "oranges", "mangoes", "tomatoes", "strawberries"]
    )
    
    uploaded_file = tf.file_uploader(
        f"Upload a live {fruit_choice} photo...", 
        type=["jpg", "jpeg", "png"]
    )
    
    analyze_button = tf.button(
        f"🧠 Run SAM 3 Deep Inspection on {fruit_choice.capitalize()}", 
        type="primary", 
        disabled=(uploaded_file is None)
    )

with col2:
    tf.header("📊 Real-Time Automated Metrics")
    
    if uploaded_file is not None:
        # Create a container slot to dynamically swap the image after the API loads
        image_slot = tf.empty()
        
        # Initially display the raw uploaded file
        img = Image.open(uploaded_file)
        image_slot.image(img, caption=f"Target {fruit_choice.capitalize()} Field Display", use_container_width=True)
        
        if analyze_button:
            with tf.spinner(f"Streaming data to Cloud... SAM 3 is targeting '{fruit_choice}'..."):
                img_byte_arr = io.BytesIO()
                img.save(img_byte_arr, format='JPEG')
                img_bytes = img_byte_arr.getvalue()
                
                client = CloudVisionClient()
                report = client.process_image(img_bytes, target_fruit=fruit_choice)
                
            if report.get("status") == "success":
                tf.success("Analysis Complete!")
                
                # NEW VISUALIZATION FEATURE: Decode and swap with the bounding box image from Colab
                if "annotated_image" in report and report["annotated_image"]:
                    encoded_data = report["annotated_image"]
                    decoded_bytes = base64.b64decode(encoded_data)
                    annotated_img = Image.open(io.BytesIO(decoded_bytes))
                    # Swap the image in the placeholder slot
                    image_slot.image(annotated_img, caption="SAM 3 Real-Time AI Visual Inspection Map", use_container_width=True)
                
                metric_col1, metric_col2, metric_col3 = tf.columns(3)
                metric_col1.metric(f"Total {fruit_choice.capitalize()} Detected", report["inventory_count"])
                metric_col2.metric("Bruised/Defective Areas Found", report["detected_defects"])
                metric_col3.metric("Shelf Health Grade", f"{report['health_score_percentage']}%")
                
                if report["health_score_percentage"] < 70:
                    tf.error("⚠️ ACTION REQUIRED: High volume of visual anomalies detected. Alerts sent to floor staff.")
                else:
                    tf.success("✅ SHELF STATUS GOOD: Produce batch matches fresh market parameters.")
            else:
                tf.error(f"Execution Failed: {report.get('message')}")
    else:
        tf.info("Please upload an image from the control panel to initialize the computer vision system pipeline.")