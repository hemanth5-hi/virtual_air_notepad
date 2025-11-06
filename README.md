# ✋ Virtual Air Notepad

An AI-powered notepad that lets you **write in the air using your fingers**, tracked via webcam.

### ✨ Features
- Draw and erase using hand gestures.
- Gesture-based color palette and keyboard shortcuts.
- Real-time video preview using PyQt5.
- Optional Flask streaming for remote students.

### 🎨 Controls
| Action | Gesture / Shortcut |
|--------|--------------------|
| Draw | Index up, middle down or `D` key |
| Erase | Two fingers up or `E` key |
| Change color | Hover finger over color bar or keys (R/G/B/Y/W) |
| Clear | `C` key |

### ⚙️ Installation
```bash
git clone https://github.com/hemanth5-hi/virtual-air-notepad.git
cd virtual-air-notepad
pip install -r requirements.txt
python virtual_air_notepad.py
