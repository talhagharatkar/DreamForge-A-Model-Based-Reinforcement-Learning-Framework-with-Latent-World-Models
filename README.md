# DreamForge-A-Model-Based-Reinforcement-Learning-Framework-with-Latent-World-Models
Latent Dreamer is a research-oriented implementation of a Dreamer-style Model-Based Reinforcement Learning framework.
Instead of learning directly from millions of environment interactions, the agent first builds a compact latent world model of its environment and then learns optimal behavior by imagining future trajectories entirely within this learned representation.
This approach dramatically improves sample efficiency, making reinforcement learning faster, more stable, and computationally efficient.

✨ Features
🧠 Recurrent State Space Model (RSSM)
🎯 Dreamer-style latent imagination
🚀 Actor-Critic policy optimization
📷 CNN Encoder & Decoder
📈 TD(λ) return estimation
🔄 Sequence Replay Buffer
📊 Training visualization
⚡ PyTorch implementation
📚 Research-friendly modular codebase
🧪 Unit-tested components
🏗 Architecture
             Environment
                   │
                   ▼
         CNN Visual Encoder
                   │
                   ▼
         Recurrent State Space Model
          (GRU + Latent Variables)
                   │
      ┌────────────┴────────────┐
      ▼                         ▼
 Reward Predictor        Discount Predictor
      │
      ▼
  Latent Imagination
      │
      ▼
 Actor ─────────► Critic
      │
      ▼
 Environment Action
📂 Project Structure
latent-dreamer/
│
├── configs/
│   ├── env/
│   ├── model/
│   └── config.yaml
│
├── docs/
│   └── technical_documentation.md
│
├── src/
│   └── latent_dreamer/
│       ├── world_model/
│       ├── buffers/
│       ├── training/
│       ├── evaluation/
│       ├── visualization/
│       └── backend/
│
├── frontend/
├── scripts/
├── tests/
├── notebooks/
├── assets/
├── docker-compose.yml
└── README.md
⚙️ Installation
git clone https://github.com/yourusername/latent-dreamer.git

cd latent-dreamer

pip install -e .

or

pip install -r requirements.txt
🚀 Training

Train on Pendulum

python -m latent_dreamer.train env=pendulum

Train on CarRacing

python -m latent_dreamer.train env=carracing

Train PPO baseline

python -m latent_dreamer.train experiment=ppo
📊 Dashboard

The optional dashboard provides

Live Reward Curves
Reconstruction Images
Latent Space Visualization
Policy Statistics
Training Losses

Run backend

uvicorn latent_dreamer.backend.main:app --reload

Run frontend

npm install
npm run dev
🧪 Testing

Run all tests

pytest

Coverage

pytest --cov
📚 References
Dreamer (ICLR 2020)
DreamerV2 (ICLR 2021)
DreamerV3 (Nature 2023)
PlaNet
World Models
📖 Citation
@misc{latentdreamer2026,
  title={Latent Dreamer: Learning Predictive World Models for Sample-Efficient Reinforcement Learning},
  author={Talha Gharatkar},
  year={2026},
  howpublished={GitHub Repository},
  url={https://github.com/yourusername/latent-dreamer}
}
👨‍💻 Author

Talha Gharatkar

M.Sc. Data Science & Big Data Analytics

Research Interests

Reinforcement Learning
World Models
Computer Vision
Deep Learning
AI Systems
