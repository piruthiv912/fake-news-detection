#!/bin/bash
echo "Installing requirements..."
pip3 install -r requirements.txt
echo "Downloading NLTK data..."
python3 -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"
echo "Setup complete!"
