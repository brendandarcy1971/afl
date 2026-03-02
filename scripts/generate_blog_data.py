"""Generate web/public/blog.json from blog/posts/*.md files."""

import sys
import json
import re
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

try:
    import markdown
    _HAS_MARKDOWN = True
except ImportError:
    _HAS_MARKDOWN = False


def parse_frontmatter(text: str) -> tuple:
    """Split YAML frontmatter from body. Returns (frontmatter_dict, body_str)."""
    if not text.startswith('---'):
        return {}, text

    parts = text.split('---', 2)
    if len(parts) < 3:
        return {}, text

    frontmatter_text = parts[1].strip()
    body = parts[2].strip()

    meta = {}
    for line in frontmatter_text.splitlines():
        if ':' not in line:
            continue
        key, _, value = line.partition(':')
        key = key.strip()
        value = value.strip()

        # Parse tags list: [Tips, Analysis] or ["Tips", "Analysis"]
        if value.startswith('[') and value.endswith(']'):
            inner = value[1:-1]
            tags = [t.strip().strip('"').strip("'") for t in inner.split(',')]
            meta[key] = [t for t in tags if t]
        else:
            meta[key] = value.strip('"').strip("'")

    return meta, body


def md_to_html(body: str) -> str:
    """Convert Markdown body to HTML."""
    if _HAS_MARKDOWN:
        return markdown.markdown(body, extensions=['tables', 'fenced_code'])
    # Fallback: basic paragraph wrapping only
    paragraphs = body.strip().split('\n\n')
    html_parts = []
    for p in paragraphs:
        p = p.strip()
        if p.startswith('#'):
            level = len(p) - len(p.lstrip('#'))
            level = min(level, 6)
            content = p.lstrip('#').strip()
            html_parts.append(f'<h{level}>{content}</h{level}>')
        else:
            lines = p.replace('\n', '<br>')
            html_parts.append(f'<p>{lines}</p>')
    return '\n'.join(html_parts)


def slug_from_filename(filename: str) -> str:
    """Derive slug from filename like '2026-03-05-opening-round.md'."""
    name = Path(filename).stem
    # Strip leading date prefix YYYY-MM-DD- if present
    name = re.sub(r'^\d{4}-\d{2}-\d{2}-', '', name)
    return name


def generate_blog_data():
    repo_root = Path(__file__).parent.parent
    posts_dir = repo_root / 'blog' / 'posts'
    output_path = repo_root / 'web' / 'public' / 'blog.json'

    if not posts_dir.exists():
        print(f"No blog/posts directory found at {posts_dir}")
        output_path.write_text(json.dumps({"posts": []}, indent=2))
        return

    md_files = sorted(posts_dir.glob('*.md'), reverse=True)
    print(f"Found {len(md_files)} post(s)")

    posts = []
    for md_file in md_files:
        text = md_file.read_text(encoding='utf-8')
        meta, body = parse_frontmatter(text)

        slug = slug_from_filename(md_file.name)
        title = meta.get('title', slug)
        date = str(meta.get('date', ''))
        tags = meta.get('tags', [])
        excerpt = meta.get('excerpt', body[:200].replace('\n', ' ') + '...')
        content_html = md_to_html(body)

        posts.append({
            'slug': slug,
            'title': title,
            'date': date,
            'tags': tags,
            'excerpt': excerpt,
            'content_html': content_html,
        })
        print(f"  ✅ {md_file.name} → {slug}")

    output = {'posts': posts}
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"\n✅ blog.json written to {output_path} ({len(posts)} post(s))")


if __name__ == '__main__':
    generate_blog_data()
