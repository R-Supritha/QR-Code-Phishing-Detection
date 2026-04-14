"""
main.py — Project entry point.

Usage:
    python main.py train      # Train the model
    python main.py evaluate   # Evaluate and generate plots
    python main.py app        # Launch the Flask web app
    python main.py            # Default: launch app
"""

import sys
import os

def run_train():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.', 'src'))
    from src.train_model import train
    train()

def run_evaluate():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '.', 'src'))
    from src.evaluate import evaluate
    evaluate()

def run_app():
    import app
    app.app.run(debug=True, host='0.0.0.0', port=5000)

if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'app'

    if cmd == 'train':
        print("[main] Training model…")
        run_train()
    elif cmd == 'evaluate':
        print("[main] Evaluating model…")
        run_evaluate()
    elif cmd == 'app':
        print("[main] Starting Flask app on http://localhost:5000")
        run_app()
    else:
        print(f"Unknown command '{cmd}'. Use: train | evaluate | app")
        sys.exit(1)