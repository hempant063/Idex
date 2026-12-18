# Mountain Locator (Streamlit + PyTorch + OpenCV SIFT)

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
streamlit run app.py
```
First run downloads ResNet-50 ImageNet weights (~100 MB). A GPU is used automatically if available.

Files: `app.py` (UI), `locator.py` (SIFT/ASIFT + RANSAC, PyTorch multi-scale deep matcher, synthetic test generator).
