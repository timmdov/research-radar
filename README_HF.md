---
title: AI Research Trend Radar
emoji: 📚
colorFrom: indigo
colorTo: pink
sdk: streamlit
sdk_version: 1.40.0
app_file: app.py
pinned: false
short_description: Discover and track arXiv AI topics with an LLM weekly digest.
---

# AI Research Trend Radar

Discover and track research topics on arXiv **cs.AI**, **cs.LG**, **cs.CL** by
embedding abstracts and topic-modelling them with BERTopic, show **emerging** and
**fading** topics across weeks, and generate a grounded **"What's new this week?"**
digest written by Gemini. Citations and affiliations come from OpenAlex.

This Space runs the Streamlit dashboard. See the project
[GitHub repository](https://github.com/timmdov/research-radar) for full
documentation, the code, tests, and the "experiences and lessons learned" writeup.

## Using the Space

1. **Topic discovery** — pick a date range (minimum two weeks) and a per-week paper
   cap, then collect + discover topics. Collection honors arXiv's polite pacing, so
   a first run takes a few minutes.
2. **Weekly trends** — pick a timeline to see emerging/fading topics over the
   collected weeks.
3. **Weekly digest** — generate a grounded summary for a week (needs the Gemini
   secret below).
4. **Evaluation tab** — compare BERTopic to a TF-IDF + K-means baseline.

## Configuration (Space secrets)

Set these under **Settings → Variables and secrets**:

- `GEMINI_API_KEY` (secret) — enables the weekly digest and LLM topic names.
  Without it, topics still work with keyword labels and the digest is disabled.
- `OPENALEX_CONTACT_EMAIL` (variable, optional) — joins OpenAlex's polite pool.

The app stores its SQLite database and model cache in the Space's ephemeral working
directory; collected data resets when the Space restarts/rebuilds.
