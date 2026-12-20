# Put the app online

Two free accounts are needed: [GitHub](https://github.com) to hold the code, and
[Streamlit Community Cloud](https://share.streamlit.io) to run it. Anyone with the link will be able to open the app.

## 1. Put the code on GitHub

Your whole Windows user folder is already a Git repository, so this project needs its **own** one.
Run these from the `retailmind` folder, one at a time:

```
git init
git add .
git status
```

**Stop and check the list.** `.env` must not be in it. If it is, do not go on. Then:

```
git commit -m "RetailMind Lite"
```

On GitHub, create an empty repository called `retailmind-lite`, and run the two commands it shows under
"push an existing repository".

## 2. Start the app

1. Open [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app**.
2. Pick your repository and set the main file to `app.py`.
3. Open **Advanced settings** and choose Python **3.12**. Versions 3.13 and 3.14 also work, but not others.
4. In **Secrets**, type this line yourself, with your key between the quotes:
   `GROQ_API_KEY = "your key"`
5. Choose **Deploy**. The first start takes several minutes, because it installs the libraries.

## 3. Check it

- Sales shows £19.10M, and the Churn page opens.
- Ask the reviews: "Do any clothes shrink?" Open a source and compare.
- Open the link on your phone, signed out, to see what visitors see.

## Good to know

- The app uses about 940 MB of memory. Streamlit listed a limit of about 2.7 GB, and it can change.
- The free Groq plan allows 100 requests a day, shared by all visitors. The app stops at 10 questions per visit.
- If a key ever leaks, delete it at [console.groq.com/keys](https://console.groq.com/keys) and make a new one.
