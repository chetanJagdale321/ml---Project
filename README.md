# ML Projects

Two beginner-friendly machine learning projects, each runnable on its own with sample data.

1. **[Stock Price Predictor](stock-price-predictor/)** — predicts next-day stock prices using Linear Regression and Random Forest on technical indicators.
2. **[Spam Email Classifier](spam-email-classifier/)** — classifies messages as spam or ham using TF-IDF + Naive Bayes / SVM.

Each folder has its own `README.md`, `requirements.txt`, and a single runnable Python script.

---

## Uploading this project to GitHub (easy steps)

### Option A: Using the GitHub website (no command line needed)
1. Go to [github.com](https://github.com) and log in (create a free account if you don't have one).
2. Click the **+** icon (top right) → **New repository**.
3. Name it (e.g. `ml-projects`), choose **Public** or **Private**, then click **Create repository**.
4. On the new repo page, click **"uploading an existing file"**.
5. Drag and drop all the files/folders from this project into the upload box.
6. Scroll down, write a commit message like "Initial commit", and click **Commit changes**.

That's it — your project is now on GitHub!

### Option B: Using Git command line
If you have Git installed, run these commands from inside this `ml-projects` folder:

```bash
# 1. Initialize a git repository
git init

# 2. Add all files
git add .

# 3. Make your first commit
git commit -m "Initial commit: stock price predictor and spam classifier"

# 4. Create a new repo on GitHub (via website, as in Option A steps 1-3), then link it:
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# 5. Push your code
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name.

### Tip
If `git push` asks for a password and rejects it, GitHub now requires a **Personal Access Token** instead of your account password. Create one at:
GitHub → Settings → Developer settings → Personal access tokens → Generate new token (give it "repo" permissions), then use that token as your password when prompted.
