import os
import cv2
from typing import List, Tuple
from transformers import AutoProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import torch

# Suppress TensorFlow and transformers verbose logging
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

print("🎨 Loading OpenAI CLIP Vision Models...")
print("   ├─ 📦 Loading CLIP-ViT-Base-Patch32...")
clip_processor = AutoProcessor.from_pretrained("openai/clip-vit-base-patch32")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
print("   │  ✅ CLIP Base model loaded")

print("   ├─ 📦 Loading CLIP-ViT-Large-Patch14...")
clip_large_processor = AutoProcessor.from_pretrained("openai/clip-vit-large-patch14")
clip_large_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
print("   │  ✅ CLIP Large model loaded")

print("   └─ 📦 Loading BLIP Image Captioning...")
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
print("      ✅ BLIP model loaded")
print("🎨 All Vision Models Ready!\n")

def process_scene_tier1(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps) if fps > 0 else 1
    frame_count = 0
    anomaly_probs = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # Comprehensive text prompts including aggressive behaviors
            texts = [
                "person sitting normally in chair or standing upright",
                "person working at desk or normal daily activity", 
                "person walking or moving normally",
                "person fallen on floor unconscious or injured",
                "person crawling on ground in distress",
                "person punching or fighting aggressively",
                "person making threatening gestures or violent movements"
            ]
            inputs = clip_processor(text=texts, images=image, return_tensors="pt", padding=True)
            outputs = clip_model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)[0]
            
            # Normal activities: indices 0, 1, 2
            # Anomaly activities: indices 3, 4, 5, 6
            normal_prob = max(probs[0], probs[1], probs[2])  # Max of normal activities
            anomaly_prob = max(probs[3], probs[4], probs[5], probs[6])  # Max of anomaly activities
            
            # Add to anomaly_probs if anomaly exceeds normal by reasonable margin
            if anomaly_prob > normal_prob * 1.3:  # Original working threshold
                anomaly_probs.append(anomaly_prob.item())
            else:
                anomaly_probs.append(0.0)
        frame_count += 1

    cap.release()
    return max(anomaly_probs) if anomaly_probs else 0.0

def process_scene_tier2(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps) if fps > 0 else 1
    frame_count = 0
    captions = []
    anomaly_probs = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            # BLIP Captioning
            inputs = blip_processor(images=image, return_tensors="pt")
            generated_ids = blip_model.generate(**inputs)
            caption = blip_processor.decode(generated_ids[0], skip_special_tokens=True)
            captions.append(caption)
            
            # CLIP ViT-L/14 for anomaly prob with comprehensive prompts
            texts = [
                "person sitting normally in chair or standing upright",
                "person working at desk or normal daily activity", 
                "person walking or moving normally",
                "person fallen on floor unconscious or injured",
                "person crawling on ground in distress",
                "person punching or fighting aggressively",
                "person making threatening gestures or violent movements"
            ]
            inputs = clip_large_processor(text=texts, images=image, return_tensors="pt", padding=True)
            outputs = clip_large_model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1)[0]
            
            # Normal activities: indices 0, 1, 2
            # Anomaly activities: indices 3, 4, 5, 6
            normal_prob = max(probs[0], probs[1], probs[2])  # Max of normal activities
            anomaly_prob = max(probs[3], probs[4], probs[5], probs[6])  # Max of anomaly activities
            
            # Add to anomaly_probs if anomaly exceeds normal by reasonable margin
            if anomaly_prob > normal_prob * 1.3:  # Original working threshold
                anomaly_probs.append(anomaly_prob.item())
            else:
                anomaly_probs.append(0.0)
        frame_count += 1

    cap.release()
    return captions, max(anomaly_probs) if anomaly_probs else 0.0

# Existing code...
def process_scene_frame(image_array):
    image = Image.fromarray(image_array)
    # Comprehensive text prompts including aggressive behaviors
    texts = [
        "person sitting normally in chair or standing upright",
        "person working at desk or normal daily activity", 
        "person walking or moving normally",
        "person fallen on floor unconscious or injured",
        "person crawling on ground in distress",
        "person punching or fighting aggressively",
        "person making threatening gestures or violent movements"
    ]
    inputs = clip_processor(text=texts, images=image, return_tensors="pt", padding=True)
    outputs = clip_model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)[0]
    
    # Normal activities: indices 0, 1, 2
    # Anomaly activities: indices 3, 4, 5, 6
    normal_prob = max(probs[0], probs[1], probs[2])  # Max of normal activities
    anomaly_prob = max(probs[3], probs[4], probs[5], probs[6])  # Max of anomaly activities
    
    # Return the anomaly probability based on relative strength
    # Calculate anomaly ratio: how strong is anomaly signal relative to normal
    anomaly_ratio = anomaly_prob.item() / (normal_prob.item() + 1e-6)  # Add small epsilon to avoid division by zero
    
    # Return anomaly probability if the ratio indicates potential concern
    # Samsung Demo: Higher threshold for better precision and speed
    result = anomaly_prob.item() if anomaly_ratio > 0.30 else 0.0  # If anomaly is >30% of normal strength (Samsung optimized)
    
    # Debug logging to see what's happening
    print(f"🎬 Scene Debug: normal_prob={normal_prob:.3f}, anomaly_prob={anomaly_prob:.3f}, ratio={anomaly_ratio:.3f}, threshold=0.30, result={result:.3f}")
    
    return result

def process_scene_tier2_frame(image_array):
    image = Image.fromarray(image_array)
    caption_candidates = generate_caption_candidates(image)
    caption, _ = select_best_caption(image, caption_candidates)
    
    # Comprehensive text prompts for tier 2 analysis including aggressive behaviors
    texts = [
        "person sitting normally in chair or standing upright",
        "person working at desk or normal daily activity", 
        "person walking or moving normally",
        "person fallen on floor unconscious or injured",
        "person crawling on ground in distress",
        "person punching or fighting aggressively",
        "person making threatening gestures or violent movements"
    ]
    inputs = clip_large_processor(text=texts, images=image, return_tensors="pt", padding=True)
    outputs = clip_large_model(**inputs)
    logits_per_image = outputs.logits_per_image
    probs = logits_per_image.softmax(dim=1)[0]
    
    # Normal activities: indices 0, 1, 2
    # Anomaly activities: indices 3, 4, 5, 6
    normal_prob = max(probs[0], probs[1], probs[2])  # Max of normal activities
    anomaly_prob = max(probs[3], probs[4], probs[5], probs[6])  # Max of anomaly activities
    
    # Return anomaly probability if it exceeds normal by reasonable margin
    anomaly_max = anomaly_prob.item() if anomaly_prob > normal_prob * 1.3 else 0.0
    return [caption], anomaly_max


def generate_caption_candidates(image) -> List[str]:
    prompts = [None, "a surveillance camera scene of", "a person in a scene where"]
    candidates = []
    for prompt in prompts:
        inputs = blip_processor(images=image, text=prompt, return_tensors="pt") if prompt else blip_processor(images=image, return_tensors="pt")
        generated_ids = blip_model.generate(**inputs, max_new_tokens=40)
        candidate = blip_processor.decode(generated_ids[0], skip_special_tokens=True).strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def select_best_caption(image, candidates: List[str]) -> Tuple[str, float]:
    if not candidates:
        return "", 0.0
    inputs = clip_large_processor(text=candidates, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = clip_large_model(**inputs).logits_per_image[0]
        probabilities = logits.softmax(dim=0)
        best_index = int(probabilities.argmax().item())
    return candidates[best_index], float(probabilities[best_index].item())


def compute_image_embedding(image_array):
    """Return a normalized CLIP frame embedding for temporal video pooling."""
    image = Image.fromarray(image_array)
    inputs = clip_large_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        features = clip_large_model.get_image_features(pixel_values=inputs["pixel_values"])
        features = features / features.norm(dim=-1, keepdim=True)
    return features[0].cpu().numpy()


def compute_caption_alignment(image_array, caption):
    """Return normalized CLIP image-text alignment for a generated caption."""
    if not caption:
        return 0.0
    image = Image.fromarray(image_array)
    inputs = clip_large_processor(
        text=[caption], images=image, return_tensors="pt", padding=True
    )
    with torch.no_grad():
        image_features = clip_large_model.get_image_features(pixel_values=inputs["pixel_values"])
        text_features = clip_large_model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask")
        )
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        cosine = (image_features * text_features).sum(dim=-1).item()
    return float(max(0.0, min(1.0, (cosine + 1.0) / 2.0)))