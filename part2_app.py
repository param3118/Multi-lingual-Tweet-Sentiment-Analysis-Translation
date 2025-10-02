from flask import Flask, render_template, request
import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import warnings

warnings.filterwarnings("ignore")

app = Flask(__name__)

# Load suitable pre-trained models from Hugging Face
app.logger.info("Initializing ML models...")
sentiment_analyzer = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest")
translator = pipeline("translation", model="facebook/nllb-200-distilled-600M")
# Using a zero-shot model optimized for NLI tasks
zero_shot_classifier = pipeline("zero-shot-classification", model="cross-encoder/nli-deberta-v3-base")
app.logger.info("Models loaded successfully.")


@app.route('/')
def home():
    """Renders the file upload page."""
    return render_template('part2.html')

@app.route('/process', methods=['POST'])
def process():
    """
    Handles the file upload and runs the ML models.
    """
    app.logger.info("Processing request...")
    if 'file' not in request.files or request.files['file'].filename == '':
        app.logger.error("No file was uploaded.")
        return render_template('error.html', error="Please upload a CSV file.")
    
    file = request.files['file']
    app.logger.info(f"Received file: {file.filename}")
    
    try:
        # FIX: Specify encoding and column names for the Sentiment140 dataset
        column_names = ['target', 'ids', 'date', 'flag', 'user', 'text']
        df = pd.read_csv(file, encoding='ISO-8859-1', header=None, names=column_names)
        app.logger.info(f"File '{file.filename}' loaded into DataFrame.")
    except Exception as e:
        app.logger.error(f"Could not read CSV file: {e}")
        return render_template('error.html', error=f"Could not read CSV file: {e}")

    # Check for the required 'text' column after loading
    if 'text' not in df.columns:
        app.logger.error("CSV file is missing the 'text' column.")
        return render_template('error.html', error="CSV must have a 'text' column.")

    # FIX: Increase sample size to get better metric results
    texts = df['text'].astype(str).tolist()[:200]
    app.logger.info(f"Processing {len(texts)} text entries.")
    
    # 1. Evaluate Sentiment Classification
    app.logger.info("Starting sentiment classification...")
    sentiment_results_raw = sentiment_analyzer(texts)
    app.logger.info("Sentiment classification completed.")
    sentiment_results = []
    sent_pred_binary = []

    # Initialize counters for each sentiment category
    positive_count = 0
    negative_count = 0
    neutral_count = 0

    for i, t in enumerate(texts):
        result = sentiment_results_raw[i]
        label = result['label']
        conf = round(result['score'] * 100, 2)
        
        binary_label = 'N/A'
        if 'positive' in label.lower() or 'pos' in label:
            binary_label = 1
            positive_count += 1
        elif 'negative' in label.lower() or 'neg' in label:
            binary_label = 0
            negative_count += 1
        elif 'neutral' in label.lower() or 'neu' in label:
            neutral_count += 1

        sentiment_results.append({'text': t, 'sentiment': label, 'confidence': conf, 'binary_label': binary_label})
        sent_pred_binary.append(binary_label)

    # Log the counts of each category
    app.logger.info(f"Sentiment prediction counts for the current sample:")
    app.logger.info(f"Positive: {positive_count}")
    app.logger.info(f"Negative: {negative_count}")
    app.logger.info(f"Neutral: {neutral_count}")


    # Calculate metrics based on the dataset's labels
    accuracy = precision = recall = f1 = None
    if 'target' in df.columns:
        app.logger.info("Calculating sentiment metrics...")
        df['target'] = df['target'].astype(str)
        
        y_true = []
        y_pred = []
        for i, pred_label in enumerate(sent_pred_binary):
            true_label = df['target'].iloc[i]
            
            # Check if both prediction and true label are valid (non-neutral)
            if pred_label != 'N/A' and (true_label == '0' or true_label == '4'):
                # Map true label: 0 -> 0 (negative), 4 -> 1 (positive)
                y_true.append(0 if true_label == '0' else 1)
                
                # Map predicted label: 'pos' -> 1, 'neg' -> 0
                y_pred.append(pred_label)
        
        if y_true and y_pred:
            # FIX: Only calculate metrics if there are predictions for both classes
            unique_preds = set(y_pred)
            if 0 in unique_preds and 1 in unique_preds:
                accuracy = round(accuracy_score(y_true, y_pred) * 100, 2)
                precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
                precision, recall, f1 = round(precision * 100, 2), round(recall * 100, 2), round(f1 * 100, 2)
                app.logger.info("Sentiment metrics calculated successfully.")
            else:
                app.logger.warning("Not enough variety in predictions to calculate all metrics.")

    # 2. Translate English to Hindi
    app.logger.info("Starting translation to Hindi...")
    translated_texts = []
    try:
        translation_results_raw = translator(texts, src_lang="eng_Latn", tgt_lang="hin_Deva")
        for res in translation_results_raw:
            translated_texts.append(res['translation_text'])
        app.logger.info("Translation completed.")
    except Exception as e:
        app.logger.error(f"Translation Error: {e}")
        translated_texts = ["Translation Error"] * len(texts)
    
    translation_results = [{'original': t, 'translated': tr} for t, tr in zip(texts, translated_texts)]

    # 3. Perform Zero-Shot Classification on Hindi Tweets
    app.logger.info("Starting zero-shot classification...")

    zero_shot_labels = ["social comment", "personal opinion", "announcement", "question"]
    zero_shot_results = []
    for t in translated_texts[:10]:
        try:
            zs = zero_shot_classifier(t, zero_shot_labels)
            zero_shot_results.append({
                'text': t,
                'prediction': zs['labels'][0],
                'confidence': round(zs['scores'][0] * 100, 2),
                'all_scores': dict(zip(zs['labels'], [round(x*100,2) for x in zs['scores']]))
            })
        except Exception:
            zero_shot_results.append({'text': t, 'prediction': 'error', 'confidence': 0, 'all_scores': {}})
    app.logger.info("Zero-shot classification completed.")

    app.logger.info("Rendering results page.")
    return render_template('part2_result.html',
                           sentiment_results=sentiment_results,
                           translation_results=translation_results,
                           zero_shot_results=zero_shot_results,
                           accuracy=accuracy, precision=precision, recall=recall, f1=f1)

if __name__ == '__main__':
    app.run(port=5002, debug=True)