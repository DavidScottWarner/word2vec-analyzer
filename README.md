# Word2Vec Analyzer

Word2Vec Analyzer is a desktop tool for exploratory analysis of word usage in a text corpus. It trains Word2Vec word-embedding models on text and PDF documents you choose and lets the researcher examine a word's nearest neighbors, compare groups of words, explore relations between words, run topic models, and compare how the same word is used in models trained on different corpora.

The program opens in its own window on your computer. It does not run in a web browser. The window title is **Word2Vec Trainer and Analyzer**.

## Install and start

You need Python 3.10, 3.11, or 3.12. The program is written for those versions because the Word2Vec library (gensim) often cannot be installed on newer Python. A normal install of Python from [python.org](https://www.python.org/downloads/) includes the desktop window tools this program uses.

1. Install Python if you do not already have one of those versions.
2. Open the Terminal (on a Mac) or Command Prompt (on Windows).
3. Move into the folder that contains this README and `main.py`. You can type `cd` followed by a space, drag that folder into the terminal window, and press Return.
4. Install the required libraries:

   ```bash
   python3 -m pip install -r requirements.txt
   ```

5. Start the program:

   ```bash
   python3 main.py
   ```

If `python3` is not recognized, use `python` in both commands instead.

The first time the program starts, it creates a `models` folder next to `main.py`. That folder is where a new model is saved unless you pick another place.

## What the program does with your documents

Training and topic modeling both read `.txt` and `.pdf` files. You select the files yourself. The program does not ask for a folder.

Before it learns from the text, it keeps only words made of letters, turns them into lowercase, and removes very common words such as "the" and "and". For Word2Vec, a word must be at least two letters and must appear at least five times or it will not be in the model. For topic modeling, a word must be at least three letters, and each file is treated as one document.

## Model Trainer

Use this tab to build a Word2Vec model.

1. Click **Browse files…** and select one or more `.txt` or `.pdf` files. The list shows the files you chose, and a preview shows the first 1,000 characters of extracted text.
2. Look at **Save location**. The suggested file is `word2vec.model` inside the `models` folder. Click **Choose location…** if you want a different name or folder. Use a separate file for each corpus you want to compare later.
3. Click **Train Model**. The status line reports progress, including which training pass is underway. When it finishes, a message shows where the model was saved.

Each training uses these fixed settings: the skip-gram method, 100-number vectors, a window of five words on either side, a minimum of five occurrences, and ten passes through the documents.

### Training results vary slightly

Training uses four processor threads at once. This program does not set its own random seed. The Word2Vec library starts from a fixed default seed, but with several threads the order of the work still changes from run to run. Two trainings on the same documents therefore give slightly different nearest neighbors and distances. That difference is expected. Topic modeling, described below, uses a fixed random state, so repeating it on the same files and settings is much more stable.

## Analysis

Use this tab after you have at least one saved model.

1. Click **Browse model…** and open a `.model` file from training.
2. Type words in the box. Separate words with commas. The program lowercases them. If a word was removed during training, or appeared fewer than five times, the program reports it as unknown.
3. Click one of the three analysis buttons. The written result appears in the large text area.

**Find Conceptual Neighbors** lists the ten words closest to each word you entered.

**Compare Concepts** compares two groups. Type the groups with `vs` between them, for example `word1, word2 vs word3, word4`. The result is the distance between the centers of the two groups. A smaller distance means the groups are used more alike in that corpus.

**Analyze Relationships** needs two words separated by a comma. It reports the distance between those two words and lists other words that sit close to both of them.

**Visualization** draws the latest result as a bar chart, scatter plot, line graph, or heatmap. Click **Show Graph**, then **Save to file…** if you want to keep the picture. You can save a PNG, JPEG, or PDF.

**Compare models** repeats the analysis you just ran on a second trained model, so you can see how the same words behave in two corpora. Click **Compare models…**, choose the second model from the list or with **Browse…**, then click **Run comparison**. The written comparison is added below the earlier result. **Show Graph** then draws both models together.

For neighbor comparisons you can choose the method:

- **Jaccard Overlap** — how much the two lists of nearest neighbors share
- **Cosine Similarity of Word Vectors** — how alike the word's vector is in the two models
- **Neighbor Similarity Scores** — scores for neighbors that appear in both lists
- **Semantic Drift Magnitude** — how far the word's vector moved between the two models

If a model file name contains `2021`, its bars and points are blue. If a file name contains `2022`, they are red. Other file names use blue for the first model and red for the second.

## Topic Modeling

Use this tab to find themes in documents. This is a separate analysis from Word2Vec. It does not require a trained model.

1. Click **Browse files…** and select `.txt` or `.pdf` files. A preview shows the first 1,000 characters.
2. Set **Number of topics** (2 to 20, starting at 5) and **Words per topic** (5 to 20, starting at 10).
3. Click **Discover Topics**. The result lists each topic, the share of the corpus it accounts for, and its top words with weights.
4. Click **Save Results** to store that text in a `.txt` file.
5. Click **Visualize Topics** to open a bar chart of those shares. **Save to file…** stores the chart as a PNG, JPEG, or PDF.

## What the program saves

Nothing is uploaded anywhere. Files are written only where you choose.

- **A trained model**, when training finishes. The suggested place is `models/word2vec.model` next to the program. The Word2Vec library also writes companion numeric files beside that model. Keep those files with the `.model` file. You need all of them to open the model later.
- **A topic report**, when you click **Save Results** on the Topic Modeling tab. This is a plain text file.
- **A chart**, when you click **Save to file…** on a graph window. This can be a PNG, JPEG, or PDF.

The written analysis on the Analysis tab stays on screen. The program does not save that text unless you save a chart from it. Your source documents are not copied into the project folder. They stay where you selected them.

## License

MIT License, made by David Scott Warner. The full license text is in the `LICENSE` file.
