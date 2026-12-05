# Yicheng Fu's Homepage

Minimalist single-page academic homepage hosted on GitHub Pages with native Jekyll (zero custom plugins).

## Structure

```text
├── _config.yml           # Minimal Jekyll configuration
├── index.html            # Single-page homepage
├── _layouts/
│   ├── default.html      # Shared HTML shell
│   └── post.html         # Minimal reading layout for notes (with MathJax 3)
├── assets/
│   ├── css/style.css     # Stylesheet (light & dark mode)
│   └── js/ambient.js     # Subtle fluid ambient canvas
├── _posts/               # Markdown notes (auto-listed on homepage)
└── images/               # Portrait, research visuals, and favicons
```

## Updating Content

- **Homepage info / publications / CV**: Edit `index.html`.
- **Add a new note**: Drop a `YYYY-MM-DD-slug.md` file into `_posts/` with `title` and `date` front matter; it will automatically appear under **Notes** on the homepage once pushed.
