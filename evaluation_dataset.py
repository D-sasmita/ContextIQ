
# ============================================================
# ContextIQ - RAG Evaluation Dataset
# Source: DrivingForward.pdf
# Total questions: 20
# ============================================================

EVALUATION_DATASET = [

    # --------------------------------------------------------
    # CATEGORY 1: RESEARCH OBJECTIVE AND DATASET
    # --------------------------------------------------------

    {
        "id": 1,
        "category": "Research Objective",
        "question": "What is the main objective of DrivingForward?",
        "reference_answer": (
            "DrivingForward aims to achieve real-time, generalizable "
            "3D driving scene reconstruction from sparse, flexible "
            "surround-view camera inputs using feed-forward Gaussian Splatting."
        ),
        "expected_pages": [1, 2],
        "answerable": True
    },

    {
        "id": 2,
        "category": "Dataset",
        "question": "Which dataset was used to evaluate DrivingForward?",
        "reference_answer": (
            "The nuScenes dataset was used for the experiments."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    {
        "id": 3,
        "category": "Dataset",
        "question": "How many scenes, keyframes, and cameras are included "
                    "in the nuScenes dataset description?",
        "reference_answer": (
            "The dataset contains 1,000 driving scenes, approximately "
            "40,000 keyframes, and images captured using 6 vehicle-mounted "
            "cameras. Each scene lasts approximately 20 seconds."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    # --------------------------------------------------------
    # CATEGORY 2: MODEL ARCHITECTURE AND METHODOLOGY
    # --------------------------------------------------------

    {
        "id": 4,
        "category": "Architecture",
        "question": "What are the three main networks in DrivingForward?",
        "reference_answer": (
            "The three networks are the pose network, depth network, "
            "and Gaussian network."
        ),
        "expected_pages": [1, 3],
        "answerable": True
    },

    {
        "id": 5,
        "category": "Architecture",
        "question": "What is the role of the pose network?",
        "reference_answer": (
            "The pose network predicts vehicle motion between frames, "
            "which is used to estimate camera motion during training."
        ),
        "expected_pages": [3, 4],
        "answerable": True
    },

    {
        "id": 6,
        "category": "Architecture",
        "question": "What does the depth network predict?",
        "reference_answer": (
            "The depth network estimates a dense depth map for each input image."
        ),
        "expected_pages": [3, 4],
        "answerable": True
    },

    {
        "id": 7,
        "category": "Architecture",
        "question": "Which Gaussian parameters are predicted by the "
                    "Gaussian network?",
        "reference_answer": (
            "The Gaussian network predicts scaling factor, rotation "
            "quaternion, opacity, and color represented by spherical "
            "harmonics coefficients."
        ),
        "expected_pages": [4, 5],
        "answerable": True
    },

    {
        "id": 8,
        "category": "Methodology",
        "question": "How does DrivingForward learn depth without "
                    "ground-truth depth labels?",
        "reference_answer": (
            "It uses self-supervised photometric losses based on "
            "reconstructing target images from source images. It uses "
            "temporal, spatial, and spatial-temporal contexts to learn "
            "scale-aware depth without ground-truth depth or "
            "world-to-camera extrinsics."
        ),
        "expected_pages": [3, 4],
        "answerable": True
    },

    {
        "id": 9,
        "category": "Methodology",
        "question": "What are temporal, spatial, and spatial-temporal contexts?",
        "reference_answer": (
            "Temporal contexts use images from the same camera at "
            "different timesteps. Spatial contexts use images from "
            "adjacent cameras at the same timestep. Spatial-temporal "
            "contexts combine adjacent cameras and different timesteps."
        ),
        "expected_pages": [4],
        "answerable": True
    },

    {
        "id": 10,
        "category": "Methodology",
        "question": "Which networks are used during inference?",
        "reference_answer": (
            "The depth network and Gaussian network are used during "
            "inference. The pose network is not required."
        ),
        "expected_pages": [3, 5],
        "answerable": True
    },

    {
        "id": 11,
        "category": "Methodology",
        "question": "How are Gaussian primitive positions obtained?",
        "reference_answer": (
            "Each pixel is assigned to a Gaussian primitive. Its position "
            "is obtained by unprojecting the estimated scale-aware depth "
            "using camera intrinsics and camera-to-vehicle transformations."
        ),
        "expected_pages": [3, 4],
        "answerable": True
    },

    # --------------------------------------------------------
    # CATEGORY 3: TRAINING AND IMPLEMENTATION
    # --------------------------------------------------------

    {
        "id": 12,
        "category": "Training",
        "question": "What loss functions are used for Gaussian rendering?",
        "reference_answer": (
            "The rendering loss is a weighted combination of L2 loss "
            "and LPIPS loss. The coefficients are beta = 1 and gamma = 0.05."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    {
        "id": 13,
        "category": "Training",
        "question": "What is the overall loss function of DrivingForward?",
        "reference_answer": (
            "The overall loss is L = Lloc + lambda_render * Lrender, "
            "combining scale-aware localization loss and rendering loss."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    {
        "id": 14,
        "category": "Implementation",
        "question": "Which network architectures are used as encoders "
                    "in the implementation?",
        "reference_answer": (
            "ResNet-18 is used as the encoder for both the depth network "
            "and pose network. A U-Net encoder is used for the Gaussian network."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    {
        "id": 15,
        "category": "Training",
        "question": "What optimizer, learning rate, batch size, and number "
                    "of training epochs were used?",
        "reference_answer": (
            "The authors use the Adam optimizer with a learning rate of "
            "1 × 10^-4, a batch size of 1 containing 6 surround-view images, "
            "and train the model for 10 epochs."
        ),
        "expected_pages": [5],
        "answerable": True
    },

    # --------------------------------------------------------
    # CATEGORY 4: EXPERIMENTAL RESULTS
    # --------------------------------------------------------

    {
        "id": 16,
        "category": "Experiments",
        "question": "How was the nuScenes dataset divided for training "
                    "and validation?",
        "reference_answer": (
            "The default split uses 700 scenes for training and "
            "150 scenes for validation."
        ),
        "expected_pages": [5, 10],
        "answerable": True
    },

    {
        "id": 17,
        "category": "Experiments",
        "question": "Which metrics were used to evaluate reconstruction quality?",
        "reference_answer": (
            "The evaluation metrics are PSNR, SSIM, and LPIPS."
        ),
        "expected_pages": [5, 6],
        "answerable": True
    },

    {
        "id": 18,
        "category": "Experiments",
        "question": "What PSNR, SSIM, and LPIPS values did DrivingForward "
                    "achieve in multi-frame mode at 352 × 640 resolution?",
        "reference_answer": (
            "DrivingForward achieved PSNR of 26.06, SSIM of 0.781, "
            "and LPIPS of 0.215 in multi-frame mode."
        ),
        "expected_pages": [6],
        "answerable": True
    },

    # --------------------------------------------------------
    # CATEGORY 5: ABLATION STUDIES
    # --------------------------------------------------------

    {
        "id": 19,
        "category": "Ablation",
        "question": "What happened when scale-aware localization "
                    "was removed from the model?",
        "reference_answer": (
            "Replacing scale-aware localization with monocular depth "
            "estimation caused a significant performance drop. PSNR "
            "decreased from 21.67 to 11.96, SSIM from 0.727 to 0.466, "
            "and LPIPS increased from 0.259 to 0.772."
        ),
        "expected_pages": [7],
        "answerable": True
    },

    # --------------------------------------------------------
    # CATEGORY 6: UNANSWERABLE QUESTIONS
    # --------------------------------------------------------

    {
        "id": 20,
        "category": "Unanswerable",
        "question": "How many trainable parameters does the complete "
                    "DrivingForward model contain?",
        "reference_answer": (
            "The paper does not specify the total number of trainable "
            "parameters."
        ),
        "expected_pages": [],
        "answerable": False
    }

]
