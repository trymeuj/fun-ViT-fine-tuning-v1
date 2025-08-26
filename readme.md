# ViT Fine-tuning (DeiT-Tiny on CIFAR-10 Mini)

This project demonstrates how to **fine-tune a Vision Transformer (ViT)** on a small subset of CIFAR-10 (or MNIST) and then run inference on custom images (local or URL).

I have ran this only on CPU

---

## 📂 Project Structure
```

ViT\_finetune\_v1/
│── checkpoints/         # Saved fine-tuned model and processor
│── data/                # Datasets (downloaded automatically by torchvision)
│── venv/                # (optional) virtual environment
│── train\_vit\_tiny.py    # Script to fine-tune ViT
│── inference.py         # Script to run inference on images

````

---

## ⚙️ Training (`train_vit_tiny.py`)

1. **Dataset**  
   - Uses **CIFAR-10 mini** (5 classes: airplane, automobile, bird, cat, dog).  
   - Alternatively, set `USE_MNIST=True` for an even smaller MNIST demo.  
   - Only a few hundred samples per class are used (so training is CPU-friendly).

2. **Preprocessing**  
   - Images are resized to **224×224** (required by ViT).  
   - Normalization is handled by Hugging Face’s `AutoImageProcessor`.

3. **Model**  
   - Base model: `facebook/deit-tiny-patch16-224` (a small, CPU-friendly Vision Transformer).  
   - The classifier head is replaced with a fresh linear layer for our small number of classes.

4. **Training strategy**  
   - **Phase 1:** Freeze all weights except the classifier head → train for `EPOCHS_HEAD`.  
   - **Phase 2:** Unfreeze the **last transformer block** + classifier → light fine-tuning for `EPOCHS_UNFREEZE`.

5. **Checkpoints**  
   - After training, the model and processor are saved under:
     ```
     checkpoints/deit_tiny_cifarmini/
     ```

---

## 🔎 Inference (`inference.py`)

You can classify **any image** (local or URL):

```bash
# Local file
python inference.py --image ./dog.jpg

# URL
python inference.py --image "https://example.com/cat.png"
````

### What happens during inference:

1. The script loads the saved **model + processor** from `checkpoints/`.
2. The input image is:

   * Loaded (from file or URL, with a custom `User-Agent`).
   * Preprocessed by the processor (resizing, normalization).
3. The model outputs class logits → the class with the highest score is selected.
4. Prints the predicted label, e.g.:

   ```
   Predicted class: dog
   ```

---

## 🖥️ Notes

* Training runs on **CPU by default** (adjust `DEVICE` in `train_vit_tiny.py` if you have a GPU).
* For GPU inference, add:

  ```python
  model.to("cuda")
  inputs = {k: v.to("cuda") for k, v in inputs.items()}
  ```
* Classes used (by default):

  ```
  airplane, automobile, bird, cat, dog
  ```

---

