#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import re
from typing import Tuple
import pickle, random, os, json
from pathlib import Path
from collections import Counter
from pathlib import Path
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score


# In[ ]:
# Limit Tensorflow to starts out allocating very little memory, and as the program gets run and more GPU memory is needed
gpus = tf.config.list_physical_devices('GPU')
if gpus:
  try:
    # Currently, memory growth needs to be the same across GPUs
    for gpu in gpus:
      tf.config.experimental.set_memory_growth(gpu, True)
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
  except RuntimeError as e:
    # Memory growth must be set before GPUs have been initialized
    print(e)

class Util:
    def __init__(self):
        self.cancer = []
        self.noncancer = []
        self.model = None
        self.base_model = None
        self.train_ds = []
        self.train_headers_num_np = []
        self.train_headers_str_np = []
        self.val_ds = []
        self.test_ds = []
        self.test_labels = []
        self.fine_tune_at = 0

    #Util.load('path/') for train val data
    def load(self, img_path, header_path, random_seed=10):
        # Check image path
        omama_dir_path = Path(img_path) / "images"
        if not os.path.exists(omama_dir_path):
            print(f"File not found: {omama_dir_path}")
            print("Please update dicom_path with a valid image file path")
            return
        else:
            print(f"Found DICOM folder: {os.path.basename(omama_dir_path)}")
            omama_folder = Path(omama_dir_path)
            IDs = sorted(str(file) for file in omama_folder.rglob("*.npz"))

        # Check metadata path
        meta_dir = Path(img_path) / "metadata"

        # Get the headers
        pkl = Path(header_path)
        mapping = pickle.load(open(pkl, "rb"))

        # Get the images, labels, and headers
        noncancer = {}
        cancer = {}
        for ID in IDs :
            meta = json.load(open(meta_dir / f"{Path(ID).stem}.json"))
            if meta["label"] == "Unknown" :
                continue
        
            # Load image
            img_name = ID
            # Load window values
            wc = meta["WindowCenter"]
            ww = meta["WindowWidth"]
            window_center = float(wc[0] if hasattr(wc, '__len__') else wc)
            window_width = float(ww[0] if hasattr(ww, '__len__') else ww)
            window_min = window_center - window_width / 2
            window_max = window_center + window_width / 2

            # Load headers
            ds = mapping[Path(ID).stem]
            age_str = str(ds.PatientAge or "")
            if age_str:
                age_value = float(age_str[:-1])
                age = age_value / 12.0 if age_str[-1].upper() == "M" else age_value
            else:
                age = -1.0
            breastimplant = ds.get("BreastImplantPresent")
            if breastimplant == "None" :
                breastimplant = "NO"
            view = ds.ViewPosition
            if meta["label"] == "NonCancer" :
                if meta["PatientID"] not in noncancer.keys() :
                    noncancer[meta["PatientID"]] = []
                noncancer[meta["PatientID"]].append([img_name, [window_min, window_max], 0, 
                                                     [age, breastimplant, view]])
            else : 
                if meta["PatientID"] not in cancer.keys() :
                    cancer[meta["PatientID"]] = []
                cancer[meta["PatientID"]].append([img_name, [window_min, window_max], 1, 
                                                  [age, breastimplant, view]])
        self.noncancer = list(noncancer.items())
        self.cancer = list(cancer.items())

        # Get the random sample of fix seed
        self.random_seed = random_seed
        split_rng = random.Random(self.random_seed)
        split_rng.shuffle(self.cancer)
        split_rng.shuffle(self.noncancer) 

    #Util.load_test('path/') for test data
    def load_test(self, use_meta=True) :  
        # Select cancer patients for test data
        test_amount = int(0.25 * len(self.cancer))
        test_c = self.cancer[:test_amount]
        test_c_data = self._assign_data(test_c)
        
        # Get same numbers of images for non-cancer cases
        test_amount = int(0.25 * len(self.cancer))
        test_c = self.cancer[:test_amount]      # 25% of cancer *patients*
        test_nc = self.noncancer[:test_amount] 
        test_nc_data = self._assign_data(test_nc)

        if not test_nc_data:
            raise ValueError("No non-cancer images are available for the test split.")
        test_rng = random.Random(self.random_seed + 3)
        
        # Merge cancer and non-cancer, shuffle
        test_all = test_c_data + test_nc_data
        test_rng.shuffle(test_all)

        test_imgs, test_metadata, test_labels, test_header_num, test_header_str = self._np_setup(test_all)
        self.test_labels = test_labels
        if use_meta :
            test_ds = tf.data.Dataset.from_tensor_slices((test_imgs, test_metadata, test_labels, test_header_num, test_header_str))
        else :
            test_ds = tf.data.Dataset.from_tensor_slices((test_imgs, test_metadata, test_labels))
        test_ds = test_ds.map(self._load_image_fn(use_meta), num_parallel_calls=tf.data.AUTOTUNE)
        self.test_ds = test_ds.batch(32)
        
    #Util.sample_data to randomly sample train/val data from large collection
    def sample_data(self, use_meta=True) :
        # Select cancer patients for train/val data
        test_amount = int(0.25 * len(self.cancer))
        trainval_c = self.cancer[test_amount:]
        trainval_c_data = self._assign_data(trainval_c)
        # Get same numbers of images for non-cancer cases
        trainval_nc = self.noncancer[test_amount:]
        trainval_nc_data = self._assign_data(trainval_nc)

        cpool_imgs, cpool_metadata, cpool_labels, cpool_header_num, cpool_header_str = self._np_setup(trainval_c_data)
        ncpool_imgs, ncpool_metadata, ncpool_labels, ncpool_header_num, ncpool_header_str = self._np_setup(trainval_nc_data)

        # Create the dataset
        if use_meta :
            c_ds = tf.data.Dataset.from_tensor_slices((cpool_imgs, cpool_metadata, cpool_labels, cpool_header_num, cpool_header_str))
            nc_ds = tf.data.Dataset.from_tensor_slices((ncpool_imgs, ncpool_metadata, ncpool_labels, ncpool_header_num, ncpool_header_str))
        else :
            c_ds = tf.data.Dataset.from_tensor_slices((cpool_imgs, cpool_metadata, cpool_labels))
            nc_ds = tf.data.Dataset.from_tensor_slices((ncpool_imgs, ncpool_metadata, ncpool_labels))
        # Take the rest of cancer pool
        c_ds = c_ds.shuffle(1000)
        n_images = int((2/3) * len(cpool_imgs))
        ctrain_ds = c_ds.take(n_images).cache()
        cval_ds = c_ds.skip(n_images).cache()
        # Take unique set of images from non-cancer pool
        nc_ds = nc_ds.shuffle(len(ncpool_imgs)).take(len(cpool_imgs))
        nctrain_ds = nc_ds.take(n_images).cache()
        ncval_ds = nc_ds.skip(n_images).cache()

        # Check balance before map
        raw_train = ctrain_ds.concatenate(nctrain_ds)
        if use_meta :
            train_labels_list = [l.numpy() for _, _, l, _, _ in raw_train]
        else :
            train_labels_list = [l.numpy() for _, _, l in raw_train]
        train_labels_arr = np.array(train_labels_list).astype(int)
        neg, pos = np.bincount(train_labels_arr)
        total = neg + pos
        print('Examples:\n    Total: {}\n    Positive: {} ({:.2f}% of total)\n'.format(
            total, pos, 100 * pos / total))

        # Get the headers from the train dataset for normalizing and encoding later
        if use_meta :
            train_headers_num = [h.numpy() for _, _, _, h, _ in raw_train]
            train_headers_str = [h.numpy() for _, _, _, _, h in raw_train]
            self.train_headers_num_np = np.array(train_headers_num)
            self.train_headers_str_np = np.array(train_headers_str)
        
        # Merge and shuffle
        train_ds = ctrain_ds.concatenate(nctrain_ds)
        val_ds = cval_ds.concatenate(ncval_ds)
        train_size = n_images * 2
        train_ds = train_ds.shuffle(train_size)
        train_ds = train_ds.map(self._load_image_fn(use_meta), num_parallel_calls=tf.data.AUTOTUNE)
        self.train_ds = train_ds.batch(32)
        val_ds = val_ds.shuffle(train_size)
        val_ds = val_ds.map(self._load_image_fn(use_meta), num_parallel_calls=tf.data.AUTOTUNE)
        self.val_ds = val_ds.batch(32)

    #Util.setupResnet()
    def setupResnet(self, use_meta=True) :
        # Configure dataset performance
        AUTOTUNE = tf.data.AUTOTUNE
        self.train_ds = self.train_ds.prefetch(buffer_size=AUTOTUNE)
        self.val_ds = self.val_ds.prefetch(buffer_size=AUTOTUNE)
        self.test_ds = self.test_ds.prefetch(buffer_size=AUTOTUNE)

        # Import pretrained model
        self.base_model = tf.keras.applications.ResNet50(input_shape=(1024, 1024, 3),
                                                  include_top=False, # Don't include ImageNet classifier at the top,
                                                  weights='imagenet',
                                                 )
        # Freeze base model
        self.base_model.trainable = False
        self.base_model.summary()
        self.fine_tune_at = len(self.base_model.layers) - 50
        self.model = self._build_model(0.1, use_meta, self.train_headers_num_np, self.train_headers_str_np, resnet_preprocess)
        
        # Show input pipeline and summary
        tf.keras.utils.plot_model(self.model, "multi_input_and_output_model.png", show_shapes=True)
        self.model.summary()

        # Compile the model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate = 1e-4),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=[
                tf.keras.metrics.AUC(curve="ROC", name = 'auc'),
            ]
        )


    #Util.setupEfficientNet()
    def setupEfficientNet(self, use_meta=True) :
        # Configure dataset performance
        AUTOTUNE = tf.data.AUTOTUNE
        self.train_ds = self.train_ds.prefetch(buffer_size=AUTOTUNE)
        self.val_ds = self.val_ds.prefetch(buffer_size=AUTOTUNE)
        self.test_ds = self.test_ds.prefetch(buffer_size=AUTOTUNE)
    
        # Import pretrained model
        self.base_model = tf.keras.applications.EfficientNetB0(input_shape=(1024, 1024, 3),
                                                               include_top=False, # Don't include ImageNet classifier at the top,
                                                               weights='imagenet',
        )
        # Freeze base model
        self.base_model.trainable = False
        self.base_model.summary()
        self.fine_tune_at = len(self.base_model.layers) - 20
        self.model = self._build_model(0.2, use_meta, self.train_headers_num_np, self.train_headers_str_np, lambda x : x)
            
        # Show input pipeline and summary
        tf.keras.utils.plot_model(self.model, "multi_input_and_output_model.png", show_shapes=True)
        self.model.summary()

        # Compile the model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate = 1e-4),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=[
                tf.keras.metrics.AUC(curve="ROC", name = 'auc'),
            ]
        )

    def setupMedGemma(self, use_meta=True) :
        import os
        import torch
        from huggingface_hub import login
        from transformers import (
            AutoProcessor,
            AutoModelForImageTextToText,
            BitsAndBytesConfig,
        )
        from PIL import Image as PILImage

        run_name = "omama1024_balanced_with_meta" if use_meta else "omama1024_balanced_image_only"
        print(f"MedGemma run: {run_name}")
        OUT_DIR = f"/hpcstor6/scratch01/a/anya.tongprasith001/U54REC/medgemma_runs/{run_name}"

        # Loading model
        # Hugging face log in
        HF_TOKEN = "" #os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")
        if HF_TOKEN:
            login(HF_TOKEN)
                            
        MODEL_ID = "google/medgemma-4b-it"  # tutorial checkpoint (gated)
                            
        # Require BF16-capable GPU (Ampere+). 4090/A100/H100 are OK.
        major_cc = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
        if major_cc < 8:
            raise ValueError("This GPU does not support bfloat16. Use Ampere+ (e.g., A100/3090/4090/H100).")
        # Attention implementation: try flash-attn if installed, else safe eager
        attn_impl = "flash_attention_2" if os.environ.get("USE_FLASH_ATTENTION_2") == "1" else "eager"
                            
        # Optional: 4-bit quant (QLoRA-ready)
        USE_4BIT = os.environ.get("USE_4BIT", "0") == "1"
        bnb_config = None
        if USE_4BIT:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
                        
        # Load model
        model_kwargs = dict(
            attn_implementation=attn_impl,
            torch_dtype=torch.bfloat16,
            device_map="auto",        # will place layers on GPU
        )
        if bnb_config:
            model_kwargs["quantization_config"] = bnb_config
        #model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **model_kwargs)
                        
        # Load processor
        processor = AutoProcessor.from_pretrained(MODEL_ID)
        # Right padding avoids some batching issues
        if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
            processor.tokenizer.padding_side = "right"
                            
        # Labels
        CLASS_NAMES = ["NonCancer", "Cancer"]
                     
        # Sanity print
        print("✓ Model & processor loaded")
        
        def build_dataset() :

            # Processor
            """
            Build the HF dataset directly from self.cancer / self.noncancer
            (already patient-grouped + shuffled by Util.load()), then format
            with A/B prompts for MedGemma. No separate method — inline here.
            """
            import string
            from datasets import Dataset, DatasetDict, Features, ClassLabel, Value
            from collections import Counter

            if not self.cancer or not self.noncancer:
                raise ValueError("self.cancer / self.noncancer are empty — call Util.load() first.")

            # Same patient-level split as load_test/sample_data
            test_frac = 0.25
            val_frac_of_trainval = 1 / 3

            test_amount = int(test_frac * len(self.cancer))
            test_c, trainval_c = self.cancer[:test_amount], self.cancer[test_amount:]
            test_nc, trainval_nc = self.noncancer[:test_amount], self.noncancer[test_amount:]

            test_c_data = self._assign_data(test_c)
            test_nc_data = self._assign_data(test_nc)
            trainval_c_data = self._assign_data(trainval_c)
            trainval_nc_data = self._assign_data(trainval_nc)

            # Balance image counts after the patient-level split. Separate seeded RNGs
            split_rng = random.Random(self.random_seed)
            split_rng.shuffle(trainval_c_data)
            split_rng.shuffle(trainval_nc_data)
            trainval_nc_data = trainval_nc_data[:len(trainval_c_data)]

            if not test_nc_data:
                raise ValueError("No non-cancer images are available for the test split.")
            test_rng = random.Random(self.random_seed + 3)

            n_train = int((1 - val_frac_of_trainval) * len(trainval_c_data))
            train_records = trainval_c_data[:n_train] + trainval_nc_data[:n_train]
            val_records = trainval_c_data[n_train:] + trainval_nc_data[n_train:]
            test_records = test_c_data + test_nc_data

            random.Random(self.random_seed + 1).shuffle(train_records)
            random.Random(self.random_seed + 2).shuffle(val_records)
            test_rng.shuffle(test_records)

            # record tuple shape: (img_path, [window_min, window_max], label, [age, breastimplant, view])
            CLASSES = ["NonCancer", "Cancer"]

            if use_meta:
                features = Features({
                    "image_path": Value("string"),
                    "label": ClassLabel(names=CLASSES),
                    "age": Value("float32"),
                    "breast_implant": Value("string"),
                    "view": Value("string"),
                })
            else:
                features = Features({
                    "image_path": Value("string"),
                    "label": ClassLabel(names=CLASSES),
                })

            def make_split(records):
                if use_meta:
                    return Dataset.from_dict(
                        {
                            "image_path": [r[0] for r in records],
                            "label": [int(r[2]) for r in records],
                            "age": [float(r[3][0]) for r in records],
                            "breast_implant": [str(r[3][1] or "Unknown") for r in records],
                            "view": [str(r[3][2] or "Unknown") for r in records],
                        },
                        features=features,
                    )
                return Dataset.from_dict(
                    {
                        "image_path": [r[0] for r in records],
                        "label": [int(r[2]) for r in records],
                    },
                    features=features,
                )

            data = DatasetDict({
                "train": make_split(train_records),
                "validation": make_split(val_records),
                "test": make_split(test_records),
            })
            print("="*60)
            print("Built MedGemma dataset from self.cancer / self.noncancer (patient-level split)")
            print("="*60)
            print("Loaded:", data)

            # Verify balance
            train_dist = Counter(data["train"]["label"])
            val_dist = Counter(data["validation"]["label"])

            print(f"\nDetected classes: {CLASSES}")
            print(f"\nTrain distribution:")
            for label_idx, count in sorted(train_dist.items()):
                print(f"  {CLASSES[label_idx]}: {count:,} ({count/len(data['train'])*100:.1f}%)")
            print(f"\nValidation distribution:")
            for label_idx, count in sorted(val_dist.items()):
                print(f"  {CLASSES[label_idx]}: {count:,} ({count/len(data['validation'])*100:.1f}%)")

            # Format with A/B prefixes
            letters = list(string.ascii_uppercase)
            CLASS_PROMPTS = [f"{letters[i]}: {name}" for i, name in enumerate(CLASSES)]
            options_text = "\n".join(CLASS_PROMPTS)

            # Prompt for mammogram classification
            PROMPT = f"Classify this mammogram.\n{options_text}"

            def build_prompt(example):
                if not use_meta:
                    return PROMPT

                age = example["age"]
                age_text = f"{age:.1f} years" if age >= 0 else "Unknown"
                return (
                    f"{PROMPT}\n"
                    f"Patient metadata: age={age_text}; "
                    f"breast implant={example['breast_implant']}; "
                    f"view={example['view']}"
                )

            print(f"\nPrompt format:")
            print(f"{'-'*60}")
            print(PROMPT)
            print(f"{'-'*60}\n")

            # Format each example into chat-style messages
            def format_data(example):
                example["messages"] = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": build_prompt(example)},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": CLASS_PROMPTS[example["label"]]},
                        ],
                    },
                ]
                return example

            formatted = DatasetDict({
                "train": data["train"].map(format_data, desc="Formatting train"),
                "validation": data["validation"].map(format_data, desc="Formatting val"),
                "test": data["test"].map(format_data, desc="Formatting test"),
            })

            self.train_ds = formatted["train"]
            self.val_ds = formatted["validation"]
            self.test_ds = formatted["test"]

            # Quick peek
            print("Sample message format:")
            print(formatted["train"][0]["messages"])
            print()

        # NPZ -> PIL helper
        def load_npz_as_pil(path: str) -> PILImage:
            with np.load(path, mmap_mode="r") as data:
                arr = data["data"]
            # Ensure HxWxC (RGB)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            # Convert to uint8 [0..255]
            if arr.dtype != np.uint8:
                arr = arr.astype(np.float32)
                a, b = np.percentile(arr, [0.5, 99.5])
                if b > a:
                    arr = np.clip((arr - a) / (b - a), 0, 1)
                else:
                    arr = np.clip(arr, 0, 1)
                arr = (arr * 255.0).round().astype(np.uint8)
            return PILImage.fromarray(arr, mode="RGB")

        def training() :
            # Training
            from peft import LoraConfig
            from trl import SFTTrainer, SFTConfig
            from transformers import EarlyStoppingCallback
            from sklearn.metrics import precision_recall_fscore_support

            # LoRA config
            peft_config = LoraConfig(
                r=16,
                lora_alpha=16,
                lora_dropout=0.05,
                bias="none",
                target_modules="all-linear",
                task_type="CAUSAL_LM",
                modules_to_save=["lm_head", "embed_tokens"],
            )

            # Data collator
            def collate_fn(examples: list[dict]):
                texts = []
                images = []
                prompt_lens = []
                for ex in examples:
                    img = load_npz_as_pil(ex["image_path"])
                    images.append([img])
                    full_text = processor.apply_chat_template(
                        ex["messages"],
                        add_generation_prompt=False,
                        tokenize=False
                    ).strip()
                    texts.append(full_text)

                    # tokenize the user-only prefix (with the same image) to find where
                    # the assistant's answer starts, so metrics can score just that span
                    user_only = [m for m in ex["messages"] if m["role"] == "user"]
                    prompt_text = processor.apply_chat_template(
                        user_only,
                        add_generation_prompt=True,
                        tokenize=False
                    ).strip()
                    full_ids = processor(text=[full_text], images=[[img]], return_tensors="pt", padding=False)["input_ids"][0]
                    prompt_ids = processor(text=[prompt_text], images=[[img]], return_tensors="pt", padding=False)["input_ids"][0]
                    boundary = 0
                    max_check = min(len(full_ids), len(prompt_ids))
                    while boundary < max_check and full_ids[boundary] == prompt_ids[boundary]:
                        boundary += 1
                    prompt_lens.append(boundary)

                batch = processor(text=texts, images=images, return_tensors="pt", padding=True)

                # Labels = input_ids, mask padding and image tokens
                labels = batch["input_ids"].clone()

                # mask pad
                pad_id = processor.tokenizer.pad_token_id
                if pad_id is not None:
                    labels[labels == pad_id] = -100

                # mask image tokens
                special = processor.tokenizer.special_tokens_map
                img_token_ids = set()
                for k in ("boi_token", "eoi_token", "image_token"):
                    tok = special.get(k, None)
                    if tok is not None:
                        tid = processor.tokenizer.convert_tokens_to_ids(tok)
                        if tid is not None and tid != processor.tokenizer.unk_token_id:
                            img_token_ids.add(tid)
                img_token_ids.add(262144)

                for tid in img_token_ids:
                    labels[labels == tid] = -100

                # mask the (deterministic) prompt so loss/metrics only reflect the answer
                for i, plen in enumerate(prompt_lens):
                    labels[i, :plen] = -100

                batch["labels"] = labels
                return batch

            # Eval metrics (real F1 from the answer tokens)
            def _parse_class(text: str) -> int:
                t = text.strip().lower()
                if re.search(r"b\s*:?\s*cancer", t) and "noncancer" not in t:
                    return 1
                if re.search(r"a\s*:?\s*noncancer", t):
                    return 0
                return -1


            # Training args
            # With balanced data, we don't need class weights!
            # Standard training should work well now.

            args = SFTConfig(
                output_dir=OUT_DIR,
                num_train_epochs=8,
                per_device_train_batch_size=2,
                per_device_eval_batch_size=2,
                gradient_accumulation_steps=24,
                gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
                optim="adamw_torch_fused",
                learning_rate=2e-4,
                warmup_ratio=0.03,
                max_grad_norm=0.3,
                lr_scheduler_type="linear",
                bf16=True,
                logging_steps=50,
                eval_strategy="steps",  # was missing -> eval_steps was silently ignored
                eval_steps=500,
                report_to="none",
                dataset_kwargs={"skip_prepare_dataset": True},
                remove_unused_columns=False,
                dataloader_num_workers=4,
                label_names=["labels"],
                push_to_hub=False,
                save_strategy="steps",
                save_steps=500,  # More frequent saves since dataset is smaller
                save_total_limit=3,
                load_best_model_at_end=True,
                # macro-F1 computed from the actual decoded class decision, not a loss/token proxy
                metric_for_best_model="eval_loss",
                greater_is_better=False,
                batch_eval_metrics=False,
            )

            # Trainer
            trainer = SFTTrainer(
                model=model,
                args=args,
                train_dataset=self.train_ds,
                eval_dataset=self.val_ds,
                peft_config=peft_config,
                processing_class=processor,
                data_collator=collate_fn,
                callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
            )

            trainer.train()
            
            print("\n" + "="*60)
            print("💾 SAVING MODEL")
            print("="*60)
            trainer.save_model(OUT_DIR)
            processor.save_pretrained(OUT_DIR)
            print(f"✓ Done. Output in: {OUT_DIR}")
            print("\n💡 Next step:")
            print(f"  Update evaluation script to use: {OUT_DIR}")
            print("="*60 + "\n")

        def evaluation() :
            # Evaluation
            DEBUG_LOG_FILE = "/hpcstor6/scratch01/a/anya.tongprasith001/U54REC/medgemma_runs/evaluation_debug.jsonl"
            BASE_ID  = "google/medgemma-4b-it"   # baseline (gated—needs token/login)
            # keep HF caches off home (optional but recommended)
            os.environ.setdefault("HF_DATASETS_CACHE", "/hpcstor6/scratch01/a/anya.tongprasith001/.hf_cache/datasets")
            os.environ.setdefault("TRANSFORMERS_CACHE", "/hpcstor6/scratch01/a/anya.tongprasith001/.hf_cache/transformers")

            REFERENCES = self.test_ds["label"]

            # Build prompts (user turn only; model will complete the answer)
            def chat_to_prompt(chat_turns, prompt_processor):
                user_turns = [turn for turn in chat_turns if turn["role"] == "user"]
                return prompt_processor.apply_chat_template(
                    user_turns,
                    add_generation_prompt=True,
                    tokenize=False,
                )

            # LENIENT PARSER WITH NEGATION HANDLING
            def postprocess_text_to_label_lenient(text: str, true_label: int = None, debug_log: list = None) -> Tuple[int, str]:
                """
                Lenient parser that accepts substring matches with normalization.
                CRITICAL: Handles negations like "no cancer", "not cancer", "no signs of cancer"
                Returns: (predicted_label, reason)
    
                Based on DataCamp tutorial approach with improvements for robustness.
                """
                raw_text = text  # Keep original for logging
                t = text.strip().lower()  # Normalize: lowercase and strip
    
                # Priority 1: Check for "B: Cancer" or "B:Cancer" or "B Cancer" patterns (exact format from training)
                if re.search(r'b\s*:?\s*cancer', t):
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 1,
                            "true_label": true_label,
                            "reason": "matched_pattern_b_cancer",
                            "correct": true_label == 1 if true_label is not None else None
                        })
                    return 1, "matched_pattern_b_cancer"
    
                # Priority 2: Check for "A: NonCancer" or "A:NonCancer" or "A NonCancer" patterns
                if re.search(r'a\s*:?\s*noncancer', t):
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 0,
                            "true_label": true_label,
                            "reason": "matched_pattern_a_noncancer",
                            "correct": true_label == 0 if true_label is not None else None
                        })
                    return 0, "matched_pattern_a_noncancer"
    
                # Priority 3: Check for NEGATIONS before checking for "cancer"
                # Patterns like "no cancer", "not cancer", "no obvious signs of cancer", "no signs of cancer"
                negation_patterns = [
                    r'non-?cancerous',  # "non-cancerous", "noncancerous" - MUST BE FIRST!
                    r'no\s+(?:obvious\s+)?(?:signs?\s+of\s+)?cancer',  # "no cancer", "no signs of cancer", "no obvious signs of cancer"
                    r'not\s+cancer',  # "not cancer"
                    r'no\s+(?:evidence|indication)\s+of\s+cancer',  # "no evidence of cancer"
                    r'does\s+not\s+(?:appear|seem)\s+(?:to\s+(?:be|have)\s+)?cancer',  # "does not appear to be cancer"
                    r'doesn?\'?t\s+suggest\s+(?:malignancy|cancer)',  # "doesn't suggest malignancy", "don't suggest malignancy"
                    r'negative\s+for\s+cancer',  # "negative for cancer"
                    r'normal.*no.*cancer',  # "normal... no cancer"
                    r'absence\s+of.*(?:masses|cancer)',  # "absence of any obvious masses"
                    r'normal\s+finding',  # "normal finding"
                    r'benign',  # benign = not cancer
                ]
    
                for pattern in negation_patterns:
                    if re.search(pattern, t):
                        if debug_log is not None:
                            debug_log.append({
                                "raw_output": raw_text,
                                "normalized": t,
                                "predicted": 0,
                                "true_label": true_label,
                                "reason": f"negation_detected: {pattern}",
                                "correct": true_label == 0 if true_label is not None else None
                            })
                        return 0, f"negation_detected: {pattern}"
    
                # Priority 4: Check for substring "noncancer" (must come before general "cancer")
                if "noncancer" in t:
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 0,
                            "true_label": true_label,
                            "reason": "substring_noncancer",
                            "correct": true_label == 0 if true_label is not None else None
                        })
                    return 0, "substring_noncancer"
    
                # Priority 5: Simple substring match for "cancer" (but only if NOT negated above)
                # Check for positive cancer indicators
                positive_cancer_patterns = [
                    r'(?:suspicious|possible|probable|likely)\s+(?:\w+\s+){0,3}cancer',  # "suspicious cancer", "likely cancer"
                    r'(?:suggests?|indicates?)\s+(?:\w+\s+){0,3}(?:malignancy|cancer)',  # "suggests cancer/malignancy"
                    r'classification\s+is\s+(?:\*\*)?b\s*:?\s*cancer',  # "classification is B: Cancer"
                    r'therefore.*b\s*:?\s*cancer',  # "therefore B: Cancer"
                ]
    
                for pattern in positive_cancer_patterns:
                    if re.search(pattern, t):
                        if debug_log is not None:
                            debug_log.append({
                                "raw_output": raw_text,
                                "normalized": t,
                                "predicted": 1,
                                "true_label": true_label,
                                "reason": f"positive_cancer_pattern: {pattern}",
                                "correct": true_label == 1 if true_label is not None else None
                            })
                        return 1, f"positive_cancer_pattern: {pattern}"
    
                # Priority 6: Generic "cancer" substring (fallback - use cautiously)
                # Only match if it's not already caught by negations above
                if "cancer" in t:
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 1,
                            "true_label": true_label,
                            "reason": "substring_cancer_generic",
                            "correct": true_label == 1 if true_label is not None else None
                        })
                    return 1, "substring_cancer_generic"
    
                # Priority 7: Check for just "A" or "B" alone (sometimes model outputs just the letter)
                if re.search(r'\bb\b', t):  # \b for word boundary
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 1,
                            "true_label": true_label,
                            "reason": "matched_letter_b",
                            "correct": true_label == 1 if true_label is not None else None
                        })
                    return 1, "matched_letter_b"
    
                if re.search(r'\ba\b', t):
                    if debug_log is not None:
                        debug_log.append({
                            "raw_output": raw_text,
                            "normalized": t,
                            "predicted": 0,
                            "true_label": true_label,
                            "reason": "matched_letter_a",
                            "correct": true_label == 0 if true_label is not None else None
                        })
                    return 0, "matched_letter_a"
    
                # Failed to parse - mark as invalid
                if debug_log is not None:
                    debug_log.append({
                        "raw_output": raw_text,
                        "normalized": t,
                        "predicted": -1,
                        "true_label": true_label,
                        "reason": "unparseable",
                        "correct": None
                    })
                return -1, "unparseable"

            # batch predict WITH DEBUG LOGGING
            def batch_predict(prompts, images, model, processor, *, batch_size=32, device="cuda", 
                    dtype=torch.bfloat16, debug_log=None, **gen_kwargs):
                """
                Batch prediction with optional debug logging.

                Args:
                    debug_log: If provided, will collect debug info for all predictions
                """
                preds = []
                raw_outputs = []  # Store raw decoded text
                confidences = []

                tok = processor.tokenizer
                # SentencePiece-style tokenizers often encode a leading space as
                # part of the token, so "A" and " A" can be DIFFERENT token ids.
                # Check both variants and use whichever one actually carries
                # probability mass at generation time (see below).
                ids_a = {tok.encode("A", add_special_tokens=False)[0],
                          tok.encode(" A", add_special_tokens=False)[0]}   # NonCancer
                ids_b = {tok.encode("B", add_special_tokens=False)[0],
                          tok.encode(" B", add_special_tokens=False)[0]}   # Cancer

                # One-time sanity check so you can see in the logs whether these
                # look right (e.g. decoded piece should look like "A" / " A").
                print(f"[confidence-debug] ids_a={ids_a} -> "
                      f"{[tok.convert_ids_to_tokens(i) for i in ids_a]}")
                print(f"[confidence-debug] ids_b={ids_b} -> "
                      f"{[tok.convert_ids_to_tokens(i) for i in ids_b]}")

                for i in range(0, len(prompts), batch_size):
                    texts = prompts[i: i+batch_size]
                    imgs  = [[im] for im in images[i: i+batch_size]]  # list of lists (one image)
                    enc = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to(device)

                    # cast only floating tensors to dtype
                    for k, v in enc.items():
                        if torch.is_floating_point(v):
                            enc[k] = v.to(dtype)

                    # record prompt lengths to slice generation
                    plen = enc["input_ids"].shape[1]
        
                    with torch.inference_mode():
                        out = model.generate(
                            **enc,
                            max_new_tokens=40,
                            do_sample=False,
                            output_scores=True,             # keep pre-softmax logits
                            return_dict_in_generate=True,   # return object with scores
                            **gen_kwargs
                        )

                    sequences = out.sequences
                    # out.scores[0]: logits for the FIRST generated token, shape (batch, vocab)
                    first_step_logits = out.scores[0]

                    # decode continuation only
                    for idx, seq in enumerate(sequences):
                        ans = processor.decode(seq[plen:].tolist(), skip_special_tokens=True)
                        raw_outputs.append(ans)

                        # Get true label for this sample
                        true_label = REFERENCES[i + idx]
            
                        # Use lenient parser with debug logging
                        pred, reason = postprocess_text_to_label_lenient(ans, true_label, debug_log)
                        preds.append(pred)

                        # Confidence = P(Cancer), softmax over just the "A"/"B" logits.
                        # Take the max within each candidate-id set, since only
                        # one of the space/no-space variants is actually "live"
                        # in this model's vocabulary usage.
                        logits_a = first_step_logits[idx, list(ids_a)].float().max()
                        logits_b = first_step_logits[idx, list(ids_b)].float().max()
                        p_noncancer, p_cancer = torch.softmax(torch.stack([logits_a, logits_b]), dim=0).tolist()
                        confidences.append(p_cancer)

                        if i + idx < 5:
                            # Sanity check: does the token the model ACTUALLY
                            # picked (greedy argmax) fall inside ids_a/ids_b?
                            actual_first_id = seq[plen].item()
                            print(f"[confidence-debug] sample {i+idx}: "
                                  f"actual_first_token={tok.convert_ids_to_tokens([actual_first_id])}, "
                                  f"in_ids_a={actual_first_id in ids_a}, in_ids_b={actual_first_id in ids_b}")

                        print(f"Sample {i + idx}: pred={CLASS_NAMES[pred] if pred in (0,1) else 'INVALID'} "
                              f"P(Cancer)={p_cancer:.4f}")

                return preds, raw_outputs, confidences

            # DEBUG: Sample raw outputs
            def analyze_raw_outputs(raw_outputs, predictions, references, n_samples=10):
                """Analyze raw model outputs to understand prediction patterns."""
                print("\n" + "="*60)
                print("🔍 RAW OUTPUT ANALYSIS (Sample)")
                print("="*60)
    
                # Show examples of each category
                categories = {
                    "Correct NonCancer": [],
                    "Correct Cancer": [],
                    "Incorrect NonCancer": [],
                    "Incorrect Cancer": [],
                    "Invalid": []
                }
    
                for i, (raw, pred, ref) in enumerate(zip(raw_outputs, predictions, references)):
                    if pred == -1:
                        categories["Invalid"].append((i, raw, pred, ref))
                    elif pred == ref:
                        if ref == 0:
                            categories["Correct NonCancer"].append((i, raw, pred, ref))
                        else:
                            categories["Correct Cancer"].append((i, raw, pred, ref))
                    else:
                        if pred == 0:
                            categories["Incorrect NonCancer"].append((i, raw, pred, ref))
                        else:
                            categories["Incorrect Cancer"].append((i, raw, pred, ref))
    
                # Print samples from each category
                for category, samples in categories.items():
                    print(f"\n📌 {category} ({len(samples)} total):")
                    for i, (idx, raw, pred, ref) in enumerate(samples[:n_samples]):
                        true_label = CLASS_NAMES[ref]
                        pred_label = CLASS_NAMES[pred] if pred in (0, 1) else "INVALID"
                        print(f"  [{i+1}] Sample {idx}: True={true_label}, Pred={pred_label}")
                        print(f"      Output: {repr(raw[:200])}")  # Show first 200 chars
    
                print("="*60 + "\n")

            # load fine-tuned
            from sklearn.metrics import roc_auc_score
            import gc; gc.collect()
            from transformers import (
                AutoModelForImageTextToText,
                AutoProcessor,
                GenerationConfig,
            )
            torch.cuda.empty_cache()
            print("\n" + "="*60)
            print("🟢 LOADING FINE-TUNED MODEL")
            print("="*60)
            processor_ft = AutoProcessor.from_pretrained(OUT_DIR)
            tok_ft = processor_ft.tokenizer
            # Fix padding side for decoder-only generation
            tok_ft.padding_side = "left"

            ft = AutoModelForImageTextToText.from_pretrained(
                OUT_DIR,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            ).to("cuda").eval()

            # Set generation config
            gen_cfg = GenerationConfig.from_pretrained(BASE_ID)
            gen_cfg.update(
                do_sample=False,
                top_k=None,
                top_p=None,
                cache_implementation="dynamic",
            )
            ft.generation_config = gen_cfg
            ft.config.pad_token_id            = tok_ft.pad_token_id
            ft.generation_config.pad_token_id = tok_ft.pad_token_id
            print("="*60 + "\n")

            # Build prompts/images
            prompts = [chat_to_prompt(c, processor_ft) for c in self.test_ds["messages"]]
            images = [load_npz_as_pil(p) for p in self.test_ds["image_path"]]

            print(f"Eval set: {len(prompts)} samples")
            print(f"Using lenient parser (DataCamp-style)")
            print("="*60 + "\n")        

            # fine-tuned predictions WITH DEBUG
            print("Running fine-tuned inference with debug logging...")
            finetuned_debug_log = []
            af_preds, af_raw_outputs, af_confidences = batch_predict(
                prompts, images, ft, processor_ft, 
                batch_size=8,
                debug_log=finetuned_debug_log
            )

            print("\n" + "🟢 FINE-TUNED MODEL EVALUATION " + "🟢")

            # Analyze raw outputs
            analyze_raw_outputs(af_raw_outputs, af_preds, REFERENCES, n_samples=5)

            # SAVE DEBUG LOGS
            print("\n" + "="*60)
            print("💾 SAVING DEBUG LOGS")
            print("="*60)

            # Make sure if have directory
            os.makedirs(os.path.dirname(DEBUG_LOG_FILE), exist_ok=True)

            # Save finetuned debug log
            finetuned_debug_file = DEBUG_LOG_FILE.replace(".jsonl", "_finetuned.jsonl")
            with open(finetuned_debug_file, 'w') as f:
                for entry in finetuned_debug_log:
                    f.write(json.dumps(entry) + '\n')
            print(f"Fine-tuned debug log saved to: {finetuned_debug_file}")
            print(f"  Total entries: {len(finetuned_debug_log)}")

            # Analyze debug logs
            print("\nFine-tuned parser reasons:")
            finetuned_reasons = Counter(entry['reason'] for entry in finetuned_debug_log)
            for reason, count in finetuned_reasons.most_common():
                print(f"  {reason}: {count} ({count/len(finetuned_debug_log)*100:.1f}%)")

            print("="*60 + "\n")

            # F1-Score calculation
            af_preds_arr = np.array(af_preds)
            af_confidence_arr = np.array(af_confidences)
            references_arr = np.array(REFERENCES)
 
            valid_mask = af_preds_arr != -1
            n_invalid = int((~valid_mask).sum())
            if n_invalid > 0:
                print(f"⚠️  {n_invalid}/{len(af_preds_arr)} predictions were unparseable and are excluded from scoring.")
 
            y_pred = af_preds_arr[valid_mask].astype(int)
            y_true = references_arr[valid_mask].astype(int)
            y_prob = af_confidence_arr[valid_mask]

            # --- Diagnostics: figure out why AUC might be collapsing ---
            n = len(y_prob)
            n_distinct = len(np.unique(y_prob))
            n_ties_at_half = int((y_prob == 0.5).sum())
            sign_pred = (y_prob > 0.5).astype(int)
            # exclude exact 0.5 ties from the agreement check (ambiguous by definition)
            non_tie_mask = y_prob != 0.5
            n_mismatch = int((sign_pred[non_tie_mask] != y_pred[non_tie_mask]).sum())
            mean_prob_true_cancer = y_prob[y_true == 1].mean() if (y_true == 1).any() else float('nan')
            mean_prob_true_noncancer = y_prob[y_true == 0].mean() if (y_true == 0).any() else float('nan')

            print(f"[AUC-diagnostic] n={n}, distinct P(Cancer) values={n_distinct}, "
                  f"exact 0.5 ties={n_ties_at_half} ({100*n_ties_at_half/n:.1f}%)")
            print(f"[AUC-diagnostic] pred vs sign(P(Cancer)-0.5) mismatches (excl. ties)={n_mismatch}")
            print(f"[AUC-diagnostic] mean P(Cancer) | y_true=Cancer: {mean_prob_true_cancer:.4f}")
            print(f"[AUC-diagnostic] mean P(Cancer) | y_true=NonCancer: {mean_prob_true_noncancer:.4f}")
 
            print("\n" + "="*60)
            print("🟢 FINE-TUNED MODEL — FINAL SCORES (same calc as predict())")
            print("="*60)
            self._calculate_scores(y_pred=y_pred, y_true=y_true, y_prob=y_prob)


        build_dataset()
        #training()
        evaluation()

    def train(self) :
        # Early stopping callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                mode='max'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'best_model.keras',
                monitor='val_auc',
                save_best_only=True,
                mode='max'
            )
        ]
        
        initial_epochs = 30
        history = self.model.fit(self.train_ds, 
                  epochs=initial_epochs, 
                  validation_data = self.val_ds, 
                  callbacks = callbacks)

        self.base_model.trainable = True
        # Unfreeze only the head layers
        for layer in self.base_model.layers[:self.fine_tune_at]:
            layer.trainable = False
        # Freeze BatchNorm layers
        for layer in self.base_model.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        self.model.summary()

        # Early stopping callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_auc',
                patience=5,
                restore_best_weights=True,
                mode='max'
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'best_model.keras',
                monitor='val_auc',
                save_best_only=True,
                mode='max'
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.1, 
                patience=3)
        ]

        # Compile the model
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate = 1e-5, weight_decay = 0.01),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=[
                tf.keras.metrics.AUC(curve="ROC", name = 'auc'),
            ],
        )

        # Train the model
        fine_tune_epochs = 40
        initial_epoch = len(history.history['auc'])
        total_epochs = initial_epoch + fine_tune_epochs
        self.model.fit(self.train_ds, 
                  epochs=total_epochs,       
                  initial_epoch=initial_epoch,  
                  validation_data=self.val_ds,
                  callbacks=callbacks)

    def predict(self) :
        best_threshold = self._best_threshold()
        self.model.evaluate(self.test_ds)
        
        # Analyse confusion matrix
        y_prob = self.model.predict(self.test_ds).reshape(-1)
        y_pred = (y_prob >= best_threshold).astype(int)
        y_true = self.test_labels.astype(int)
        self._calculate_scores(y_pred, y_true)
    
    # Assign the images, metadata, and labels for setting up mix input
    def _assign_data(self, dataset) :
        all_patient = []
        for patient, data_list in dataset :
            for data in data_list :
                img = data[0]
                metadata = data[1]
                label = data[2]
                headers = data[3]
                all_patient.append((img, metadata, label, headers))
        return all_patient

    # Set up numpy array
    def _np_setup(self, dataset) :
        imgs, metadata, labels, headers_num, headers_str = [],[],[],[],[]
        for data in dataset :
            imgs.append(data[0])
            metadata.append(data[1])
            labels.append(data[2])
            headers_num.append([data[3][0]])
            headers_str.append(list(data[3][1:]))
        imgs_np = np.array(imgs)
        metadata_np = np.array(metadata, dtype=np.float32)
        labels_np = np.array(labels, dtype=np.float32)
        headers_num_np = np.array(headers_num, dtype=np.float32)
        headers_str_np = np.array(headers_str, dtype=str)
        return imgs_np, metadata_np, labels_np, headers_num_np, headers_str_np

    # For numeric features
    def _get_normalization_layer(self, index, numeric):
        normalizer = layers.Normalization(axis=None)

        # one numeric column by index, keep shape (batch, 1)
        feature = np.asarray(numeric[:, index], dtype=np.float32).reshape(-1, 1)

        normalizer.adapt(feature)
        return normalizer

    # For string categoray features
    def _get_category_encoding_layer(self, index, string, dtype, max_tokens=None):
        # Create a layer that turns strings into integer indices.
        if dtype == 'string':
            lookup = layers.StringLookup(max_tokens=max_tokens)
        # Otherwise, create a layer that turns integer values into integer indices.
        else:
            lookup = layers.IntegerLookup(max_tokens=max_tokens)

        # Prepare a `tf.data.Dataset` that only yields the feature.
        feature = np.asarray(string[:, index], dtype=str).reshape(-1, 1)

        # Learn the set of possible values and assign them a fixed integer index.
        lookup.adapt(feature)

        # Encode the integer indices.
        encoder = layers.CategoryEncoding(num_tokens=lookup.vocabulary_size())

        # Apply multi-hot encoding to the indices. The lambda function captures the
        # layer to use or include them in the Keras Functional model later.
        return lambda feature: encoder(lookup(feature))

    # Load in the images
    def _load_image(self, path, meta, label, header_num=None, header_str=None, use_meta=True):
        def read_npz(p, m):
            p = p.decode() # From byte to string
            img = np.load(p)['data']

            window_min = m[0]
            window_max = m[1]
            img = np.clip(img, window_min, window_max)
            img = (img.astype(np.float32) - window_min) / (window_max - window_min) * 255
            return img.astype(np.float32)
    
        img = tf.numpy_function(read_npz, [path, meta], tf.float32)
        img = tf.expand_dims(img, axis=-1)
        img.set_shape([1024, 1024, 1])

        if use_meta :
            num_features = [tf.expand_dims(header_num[i], axis=-1) for i in range(1)]
            str_features = [tf.expand_dims(header_str[i], axis=-1) for i in range(2)]
            return tuple([img] + num_features + str_features), label
        return (img,), label

    def _load_image_fn(self, use_meta):
        def wrapper(*args):
            return self._load_image(*args, use_meta=use_meta)
        return wrapper

    def _build_model(self, dropout_rate, use_meta, header_num, header_str, preprocess_fn) : 
        all_inputs = []
        encoded_features = []
        if use_meta : 
            input_col = tf.keras.Input(shape=(1,), dtype=tf.float32)
            layer = self._get_normalization_layer(0, header_num)
            all_inputs.append(input_col)
            encoded_features.append(layer(input_col))

            for i in range(header_str.shape[1]):
                input_col = tf.keras.Input(shape=(1,), dtype=tf.string) 
                layer = self._get_category_encoding_layer(i, header_str, dtype="string")
                all_inputs.append(input_col)
                encoded_features.append(layer(input_col))
        
        # Setup data augmentation
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal'),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])
        
        # Image branch
        # Convert image tensor from 1 channel to 3 for the model
        image_input = tf.keras.Input(shape=(1024, 1024, 1), name = 'image_input')
        x = data_augmentation(image_input)
        x = tf.keras.layers.Concatenate()([x, x, x])
        x = preprocess_fn(x)

        # Keep base model in inference mode
        x = self.base_model(x, training = False)
        x = layers.GlobalAveragePooling2D()(x) # (batch, H, W, C) becomes (batch, C) — a single feature vector per image
        #x = layers.Dense(64, activation="relu",
        #                kernel_regularizer=regularizers.l2(1e-4))(x)
        combined = layers.Dropout(dropout_rate)(x)

        if use_meta :
            # Headers branch
            header_features = layers.concatenate(encoded_features)
            h = layers.Dense(32, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(header_features)
            h = layers.Dropout(dropout_rate)(h)

            combined = layers.concatenate([x, h])

        # add activation="sigmoid" # maps feature vectors to probability score 0-1
        outputs = layers.Dense(1, activation="sigmoid")(combined) 
        model = tf.keras.Model(inputs=[image_input] + all_inputs, outputs=outputs) # wrap all layers
        return model

    def _best_threshold(self) :
        y_val_probs = self.model.predict(self.val_ds).reshape(-1)
        y_val_true = np.concatenate([y.numpy().reshape(-1) for _, y in self.val_ds]).astype(int)

        # Try thresholds from 0.01 to 0.99
        best_threshold = 0.5
        best_f1 = 0.0

        # Test different thresholds
        for threshold in np.arange(0.1, 1.0, 0.1):
            # Convert probabilities to hard 1s and 0s based on the current threshold
            y_pred_thresholded = (y_val_probs >= threshold).astype(int)
    
            # Calculate F1 score for this threshold
            current_f1 = f1_score(y_val_true, y_pred_thresholded)
    
            # Update the best one
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_threshold = threshold

        print(f"Best Threshold Found: {best_threshold:.2f}")
        print(f"Max Validation F1-Score: {best_f1:.4f}")
        return best_threshold

    def _calculate_scores(self, y_pred=None, y_true=None, y_prob=None) :
        cm = confusion_matrix(y_true, y_pred)
        
        sns.heatmap(cm, annot=True, fmt='d',
                    xticklabels=['Pred 0', 'Pred 1'],
                    yticklabels=['True 0', 'True 1'])
        plt.xlabel('Prediction')
        plt.ylabel('Label')
        plt.show()
        f1 = f1_score(y_true, y_pred)
        print(f"F1 Score: {f1:.4f}")
        
        if y_prob is not None:
            auc = roc_auc_score(y_true, y_prob)
            print(f"AUC Score: {auc:.4f}")