 # OpenTactic ⚽🧠

**Dynamic Open-Play Defensive Formation Analysis Using Symmetry-Aware Graph Attention Networks**

OpenTactic extends the geometric deep learning principles of [TacticAI](https://www.nature.com/articles/s41467-024-45965-x) from static set-pieces (corner kicks) to continuous, high-tempo open-play football. Using raw broadcast video from the **DFL Bundesliga Data Shootout**, the pipeline extracts 2D top-down player trajectories without stadium tracking sensors and recommends defensive counter-formations to close passing lanes and reduce attacking threats.

---

## 🏗️ System Architecture

1. **Detection & Multi-Object Tracking (`YOLOv8` + `ByteTrack`):**
   - Detects players and the ball per frame, extracting ground-contact foot anchors $(x_{\text{center}}, y_{\text{bottom}})$ and maintaining occlusion-resilient player IDs.
2. **Pitch Calibration & Filtering (`Pitch Keypoints` + `RANSAC Homography`):**
   - Projects broadcast pixel coordinates onto a standardized $105\text{m} \times 68\text{m}$ 2D pitch plane, filters out touchline personnel, and separates teams/referees via HSV jersey clustering.
3. **Spatiotemporal Graph Construction:**
   - Models all 22 players as nodes (encoding position $(x, y)$, velocity $(v_x, v_y)$, and ball proximity) connected by relational teammate/opponent edges.
4. **Tactical Vulnerability Modeling (`GATv2` + $D_2$ Symmetry):**
   - Learns dynamic attention weights across player interactions while enforcing $D_2$ dihedral pitch reflection symmetries for 4× data efficiency.
5. **Counter-Formation Generation (`Conditional VAE`):**
   - Generates physically realistic defensive positioning adjustments conditioned on lowering shot and passing-lane threat probabilities.

---

## 📊 Dataset

- **DFL Bundesliga Data Shootout:** 460 broadcast match video clips (30 seconds each) paired with timestamped event annotations (`play`, `challenge`, `throwin`).

---

## 🎯 Target Evaluation Metrics

- **Calibration & Tracking:** Jaccard Index for Camera Calibration ($\text{JaC}_\tau$), Reprojection Error ($< 0.5\text{m}$ target), and Higher Order Tracking Accuracy ($\text{HOTA}$).
- **Tactical & Generative Quality:** Expected Threat ($\text{xT}$) / shot probability reduction, Top-$k$ pass/receiver accuracy, and physical velocity realism loss.

---

## 🛠️ Tech Stack

- **Computer Vision & Tracking:** Python, PyTorch, Ultralytics YOLOv8, ByteTrack, OpenCV
- **Geometric Deep Learning:** PyTorch Geometric (`GATv2Conv`), Conditional Variational Autoencoder (CVAE)
- **Data Processing & Visualization:** NumPy, Pandas, SciPy (Kalman / Savitzky-Golay smoothing), `mplsoccer`

---

## 📚 References

- Wang et al. (2024). *TacticAI: An AI Assistant for Football Tactics*. Nature Communications.
- Magera et al. (2024). *A Universal Protocol to Benchmark Camera Calibration for Sports*. CVPR Workshops.
- Maglo et al. (2023). *Individual Locating of Soccer Players from a Single Moving View*. Sensors.
- Mavrogiannis & Maglogiannis (2022). *Amateur Football Analytics Using Computer Vision*. Neural Computing and Applications.

---

## 👤 Author

**Muhammed Shabeeb K**  
M.Sc. Computer Science (Machine Learning)
Department of Computer Science, University of Kerala

