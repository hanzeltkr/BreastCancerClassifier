import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from pathlib import Path
import seaborn as sns
import os, pickle, json, random
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score


class UtilMultiview:
    def __init__(self):
        self.cancer = []
        self.noncancer = []
        self.model = None
        self.base_model = None
        self.train_ds = []
        self.val_ds = []
        self.test_ds = []
        self.test_labels = []
        self.fine_tune_at = 0
        self.random_seed = 0

    #UtilMultiview.load('path/') for preparing data for
    def load(self, ROOT, random_seed=10):
        ROOT = Path(ROOT)
        META = ROOT / "metadata"
        IMGS = ROOT / "images"

        # Check image path
        if not os.path.exists(IMGS):
            print(f"File not found: {IMGS}")
            print("Please update dicom_path with a valid image file path")
        else :
            print(f"Found images folder: {os.path.basename(IMGS)}")
            img_folders = Path(IMGS)
            imgsIDs = {}
            for DIR in img_folders.iterdir() :
                patient_imgs = []
                patient_imgs = [str(file) for file in DIR.rglob("*.npz")]
                for img in patient_imgs :
                    if str(Path(img).stem) == '2.25.19039524361935755385980958996076587010-checkpoint' :
                        continue
                    imgsIDs[str(Path(img).stem)] = img
            print(len(imgsIDs))
            
        # Check metadata path
        if not os.path.exists(META):
            print(f"File not found: {META}")
            print("Please update dicom_path with a valid image file path")
        else :
            print(f"Found metadata folder: {os.path.basename(META)}")
            metaIDs = {}
            for DIR in META.iterdir() :
                patient_meta = []
                patient_meta = [str(file) for file in DIR.rglob("*.json")]
                for meta in patient_meta :
                    if str(Path(meta).stem) == '2.25.19039524361935755385980958996076587010-checkpoint' :
                        continue
                    metaIDs[str(Path(meta).stem)] = meta
            print(len(metaIDs))

        # Check if file images & metadata all matches
        if len(imgsIDs.keys()) == len(metaIDs.keys()) :
            print("Images & metadata matches")
        else :
            print("Images & metadata doesn't match")

        # Split cancer/non-cancer cases
        noncancer = {}
        cancer = {}

        for ID in metaIDs.keys() :
            meta = json.load(open(metaIDs[ID]))
            label = meta["label"]
            img_dir = imgsIDs[ID]

            # Load window values
            wc = meta["WindowCenter"]
            ww = meta["WindowWidth"]
            window_center = float(wc[0] if hasattr(wc, '__len__') else wc)
            window_width = float(ww[0] if hasattr(ww, '__len__') else ww)
            window_min = window_center - window_width / 2
            window_max = window_center + window_width / 2

            # Check in case of unknown
            if label == "Unknown" :
                continue

            #img_name = str(ID)
            view = meta["View"]
            lat = meta["ImageLaterality"]

            if label == "NonCancer" :
                if meta["PatientID"] not in noncancer.keys() :
                    noncancer[meta["PatientID"]] = []
                noncancer[meta["PatientID"]].append([img_dir, [window_min, window_max], 0, [view, lat]])
            else :
                if meta["PatientID"] not in cancer.keys() :
                    cancer[meta["PatientID"]] = []
                cancer[meta["PatientID"]].append([img_dir, [window_min, window_max], 1, [view, lat]])

        # Sort patients by ID only
        self.noncancer = sorted(noncancer.items(), key=lambda kv: kv[0])
        self.cancer = sorted(cancer.items(), key=lambda kv: kv[0])

        self.random_seed = random_seed
        split_rng = random.Random(self.random_seed)
        split_rng.shuffle(self.cancer)
        split_rng.shuffle(self.noncancer)

        # Check for wrong alignment
        def view_key(v, l):
            return ('CC' if 'cranio' in v else 'MLO', l)
        odd = 0
        # For checking counts
        counts = {('CC', 'L'): 0, ('CC', 'R'): 0, ('MLO', 'L'): 0, ('MLO', 'R'): 0}
        for pid, items in self.cancer + self.noncancer:
            keys = [view_key(it[3][0], it[3][1]) for it in items]
            for key in keys:
                if key in counts:
                    counts[key] += 1
            if sorted(keys) != [('CC','L'),('CC','R'),('MLO','L'),('MLO','R')]:
                odd += 1
        print("patients without exactly one image per view:", odd)
        self._print_image_counts("All", counts.values())
        

    def load_test(self, multiview=True, swap_aug=False):
        test_rng = random.Random(self.random_seed)

        # Select cancer patients for test data
        test_amount = int(0.25 * len(self.cancer))
        test_c = self.cancer[:test_amount]
        test_rng.shuffle(test_c)
        test_c_data = self._assign_data(test_c)

        # Select noncancer patients for test data
        test_nc = self.noncancer[:test_amount]
        test_rng.shuffle(test_nc)
        test_nc_data = self._assign_data(test_nc)

        if not test_nc_data:
            raise ValueError("No non-cancer images are available for the test split.")

        # Merge cancer and non-cancer, shuffle
        test_all = test_c_data + test_nc_data

        testCC_L_imgs, testCC_R_imgs, testMLO_L_imgs, testMLO_R_imgs, testCC_L_meta, testCC_R_meta, testMLO_L_meta, testMLO_R_meta, test_labels = self._np_setup(test_all)
        # Check counts
        self._print_image_counts("Test", (
            len(testCC_L_imgs), len(testCC_R_imgs),
            len(testMLO_L_imgs), len(testMLO_R_imgs),
        ))

        test_ds = tf.data.Dataset.from_tensor_slices(((testCC_L_imgs, testCC_R_imgs, testMLO_L_imgs, testMLO_R_imgs)
                                                     , (testCC_L_meta, testCC_R_meta, testMLO_L_meta, testMLO_R_meta)
                                                     , test_labels))
        if multiview:
            self.test_labels = test_labels
            test_ds = test_ds.map(self._load_multi_fn(swap_aug),
                                      num_parallel_calls=tf.data.AUTOTUNE)
        else:
            self.test_labels = np.repeat(test_labels, 4)
            test_ds = test_ds.flat_map(self._expand_views).map(
                self._load_single_image, num_parallel_calls=tf.data.AUTOTUNE)
        self.test_ds = test_ds.batch(32)


    def sample_data(self,multiview=True, swap_aug=False) :
        # Sample train/val data
        train_rng = random.Random(self.random_seed)

        # Select cancer patients for train/val data
        test_amount = int(0.25 * len(self.cancer))
        trainval_c = self.cancer[test_amount:]
        train_rng.shuffle(trainval_c)
        trainval_c_data = self._assign_data(trainval_c)

        # Get same numbers of patients for non-cancer cases
        trainval_nc = self.noncancer[test_amount:]
        train_rng.shuffle(trainval_nc)
        trainval_nc_data = self._assign_data(trainval_nc)

        cCC_L_imgs, cCC_R_imgs, cMLO_L_imgs, cMLO_R_imgs, cCC_L_meta, cCC_R_meta, cMLO_L_meta, cMLO_R_meta, c_labels = self._np_setup(trainval_c_data)
        ncCC_L_imgs, ncCC_R_imgs, ncMLO_L_imgs, ncMLO_R_imgs, ncCC_L_meta, ncCC_R_meta, ncMLO_L_meta, ncMLO_R_meta, nc_labels = self._np_setup(trainval_nc_data)


        # Create the dataset
        c_ds = tf.data.Dataset.from_tensor_slices(((cCC_L_imgs, cCC_R_imgs, cMLO_L_imgs, cMLO_R_imgs), 
                                                   (cCC_L_meta, cCC_R_meta, cMLO_L_meta, cMLO_R_meta), 
                                                   c_labels))
        nc_ds = tf.data.Dataset.from_tensor_slices(((ncCC_L_imgs, ncCC_R_imgs, ncMLO_L_imgs, ncMLO_R_imgs), 
                                                   (ncCC_L_meta, ncCC_R_meta, ncMLO_L_meta, ncMLO_R_meta), 
                                                   nc_labels))

        # Take the rest of cancer pool
        n_patients = int((2/3) * len(c_labels))
        ctrain_ds = c_ds.take(n_patients).cache()
        cval_ds = c_ds.skip(n_patients).cache()

        # Take unique set of images from non-cancer pool
        nc_ds = nc_ds.take(len(c_labels))
        nctrain_ds = nc_ds.take(n_patients).cache()
        ncval_ds = nc_ds.skip(n_patients).cache()

        # Check balance before map
        raw_train = ctrain_ds.concatenate(nctrain_ds)
        train_labels_list = [l.numpy() for _, _, l in raw_train]
        train_labels_arr = np.array(train_labels_list).astype(int)
        neg, pos = np.bincount(train_labels_arr)
        total = neg + pos
        print('Examples:\n    Total: {}\n    Positive: {} ({:.2f}% of total)\n'.format(total, pos, 100 * pos / total))

        # Merge and shuffle
        train_ds = ctrain_ds.concatenate(nctrain_ds)
        val_ds = cval_ds.concatenate(ncval_ds)
        
        for name, ds in (("Train", train_ds), ("Validation", val_ds)):
            count = sum(1 for _ in ds)
            self._print_image_counts(name, (count,) * 4)

        train_size = n_patients * 2
        if multiview:
            train_ds = train_ds.shuffle(train_size).map(
                self._load_multi_fn(swap_aug), num_parallel_calls=tf.data.AUTOTUNE)
            val_ds = val_ds.map(
               self._load_multi_fn(swap_aug), num_parallel_calls=tf.data.AUTOTUNE)
        else:
            train_ds = (train_ds.flat_map(self._expand_views)
                                .shuffle(train_size * 4)
                                .map(self._load_single_image, num_parallel_calls=tf.data.AUTOTUNE))
            val_ds = (val_ds.flat_map(self._expand_views)
                            .map(self._load_single_image, num_parallel_calls=tf.data.AUTOTUNE))
        self.train_ds = train_ds.batch(32)
        self.val_ds = val_ds.batch(32)    

    def _print_image_counts(self, split, counts):
        counts = list(counts)
        print(f"{split} images: {sum(counts)}")
        for view, count in zip(("CC_L", "CC_R", "MLO_L", "MLO_R"), counts):
            print(f"    {view}: {count}")

    def setupResnet(self, multiview=True, lr_separate=False) :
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
        self.model = self._build_model(0.1, resnet_preprocess, self.base_model, multiview, lr_separate)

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

    def setupEfficientNet(self, multiview=True, lr_separate=False) :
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
        self.model = self._build_model(0.2, lambda x : x, self.base_model, multiview, lr_separate)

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

    def predict(self, multiview=True) :
        best_threshold = self._best_threshold()
        self.model.evaluate(self.test_ds)

        # Analyse confusion matrix
        y_prob = self.model.predict(self.test_ds).reshape(-1)
        y_pred = (y_prob >= best_threshold).astype(int)
        y_true = self.test_labels.astype(int)
        self._calculate_scores(y_pred, y_true, y_prob)

    # Assign the images, metadata, and labels for setting up mix input
    def _assign_data(self, dataset) :
        all_patient = []
        for patient, data_list in dataset :
            for data in data_list :
                img = data[0]
                metadata = data[1]
                label = data[2]
                multiview = data[3]
                all_patient.append((img, metadata, label, multiview))
        return all_patient

    # Set up numpy array
    def _np_setup(self, dataset) :
        CC = {'cranio-caudal', 'cranio-caudal exaggerated laterally'}
        MLO = {'medio-lateral oblique'}

        CC_L, CC_R, MLO_L, MLO_R = [],[],[],[]
        metaCC_L, metaCC_R, metaMLO_L, metaMLO_R = [],[],[],[]
        labels = []
        for data in dataset :
            img=data[0]
            meta = data[1]
            label = data[2]
            view = data[3][0]
            lat = data[3][1]

            if view in CC and lat == 'L' :
                CC_L.append(img)
                metaCC_L.append(meta)
                labels.append(label)
            elif view in CC and lat == 'R' :
                CC_R.append(img)
                metaCC_R.append(meta)
            elif view in MLO and lat == 'L' :
                MLO_L.append(img)
                metaMLO_L.append(meta)
            elif view in MLO and lat == 'R' :
                MLO_R.append(img)
                metaMLO_R.append(meta)
            else :
                print(view, lat)        

        CC_L_np = np.array(CC_L)
        CC_R_np = np.array(CC_R)
        MLO_L_np = np.array(MLO_L)
        MLO_R_np = np.array(MLO_R)

        metaCC_L_np = np.array(metaCC_L, dtype=np.float32)
        metaCC_R_np = np.array(metaCC_R, dtype=np.float32)
        metaMLO_L_np = np.array(metaMLO_L, dtype=np.float32)
        metaMLO_R_np = np.array(metaMLO_R, dtype=np.float32)

        labels_np = np.array(labels, dtype=np.float32)

        return CC_L_np, CC_R_np, MLO_L_np, MLO_R_np, metaCC_L_np, metaCC_R_np, metaMLO_L_np, metaMLO_R_np, labels_np


    # Load images
    def _load_multi_image(self ,path, meta, label, swap_aug):
        def read_npz(p, m):
            p = p.decode() # From byte to string
            img = np.load(p)['data']

            window_min = m[0]
            window_max = m[1]
            img = np.clip(img, window_min, window_max)
            img = (img.astype(np.float32) - window_min) / (window_max - window_min) * 255
            return img.astype(np.float32)

        imgs = []
        for i in range(len(path)) :
            img = tf.numpy_function(read_npz, [path[i], meta[i]], tf.float32)
            img = tf.expand_dims(img, axis=-1)
            img.set_shape([1024, 1024, 1])
            imgs.append(img)

        # Random swap
        swap = tf.random.uniform([]) < 0.5
        if swap and swap_aug:
            return (imgs[1], imgs[0], imgs[3], imgs[2]), label
        return (imgs[0], imgs[1], imgs[2], imgs[3]), label

    def _load_multi_fn(self, swap_aug):
        return lambda path, meta, label: self._load_multi_image(path, meta, label, swap_aug) 
    
    # Load in single image
    def _load_single_image(self ,path, meta, label):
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
        return img, label

    # One patient (4 paths) -> 4 single-image elements
    def _expand_views(self, paths, metas, label):
        return tf.data.Dataset.from_tensor_slices((tf.stack(paths), tf.stack(metas), tf.fill([4], label)))

    def _build_model(self, dropout_rate, preprocess_fn, base_model, multiview, lr_separate) : 
        # Setup data augmentation
        data_augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip('horizontal'),
            tf.keras.layers.RandomRotation(0.2),
            tf.keras.layers.RandomContrast(0.2),
        ])

        # Multi-view branch
        if multiview :
            cc_l_input = tf.keras.Input(shape=(1024, 1024, 1), name='cc_l')
            cc_r_input = tf.keras.Input(shape=(1024, 1024, 1), name='cc_r')
            mlo_l_input = tf.keras.Input(shape=(1024, 1024, 1), name='mlo_l')
            mlo_r_input = tf.keras.Input(shape=(1024, 1024, 1), name='mlo_r')
            inputs= [cc_l_input, cc_r_input, mlo_l_input, mlo_r_input]

            def branch(n) :
                x = data_augmentation(n)
                x = tf.keras.layers.Concatenate()([x, x, x])
                x = preprocess_fn(x)

                # Keep base model in inference mode
                x = base_model(x, training = False)
                x = layers.GlobalAveragePooling2D()(x) # (batch, H, W, C) becomes (batch, C) — a single feature vector per image
                #x = layers.Dense(64, activation="relu",
                #                kernel_regularizer=regularizers.l2(1e-4))(x)
                return x

            cc_l = branch(cc_l_input)
            cc_r = branch(cc_r_input)
            mlo_l = branch(mlo_l_input)
            mlo_r = branch(mlo_r_input)

            if not lr_separate:
                # For concatenating all 4 vectors
                combined = layers.concatenate([cc_l, cc_r, mlo_l, mlo_r])
                combined = layers.Dropout(dropout_rate)(combined)
                outputs = layers.Dense(1, activation="sigmoid")(combined)

            else:
                # For each side
                l_combined = layers.concatenate([cc_l, mlo_l])
                l_combined = layers.Dropout(dropout_rate)(l_combined)
                r_combined = layers.concatenate([cc_r, mlo_r])
                r_combined = layers.Dropout(dropout_rate)(r_combined)

                # add activation="sigmoid" # maps feature vectors to probability score 0-1
                breast_head = layers.Dense(1, activation="sigmoid")
        
                l_prob = breast_head(l_combined)
                r_prob = breast_head(r_combined)
                outputs = layers.Maximum()([l_prob, r_prob]) 

        else:
            # Single Image branch
            # Convert image tensor from 1 channel to 3 for the model
            inputs = tf.keras.Input(shape=(1024, 1024, 1), name = 'image_input')
            x = data_augmentation(inputs)
            x = tf.keras.layers.Concatenate()([x, x, x])
            x = preprocess_fn(x)

            # Keep base model in inference mode
            x = base_model(x, training = False)
            x = layers.GlobalAveragePooling2D()(x) # (batch, H, W, C) becomes (batch, C) — a single feature vector per image
            #x = layers.Dense(64, activation="relu",
            #                kernel_regularizer=regularizers.l2(1e-4))(x)
            combined = layers.Dropout(dropout_rate)(x)
            # add activation="sigmoid" # maps feature vectors to probability score 0-1
            outputs = layers.Dense(1, activation="sigmoid")(combined) 

        model = tf.keras.Model(inputs=inputs, outputs=outputs) # wrap all layers
        return model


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


    def _best_threshold(self) :
        y_val_probs, y_val_true = [], []
        for x, y in self.val_ds:
            y_val_probs.append(self.model.predict(x, verbose=0).reshape(-1))
            y_val_true.append(y.numpy().reshape(-1))
        y_val_probs = np.concatenate(y_val_probs)
        y_val_true = np.concatenate(y_val_true).astype(int)

        # Try thresholds from 0.01 to 0.99
        best_threshold = 0.5
        best_f1 = 0.0

        # Test different thresholds
        for threshold in np.arange(0.01, 1.0, 0.01):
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

