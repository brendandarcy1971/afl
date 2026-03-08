"""Generate web/public/blog.json from WordPress REST API.

Also syncs local markdown posts from blog/posts/ to WordPress.
"""

import sys
import json
import re
from pathlib import Path

import os
import requests
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent.parent))

load_dotenv(Path(__file__).parent.parent / ".env")

WP_BASE_URL = os.getenv("WP_BASE_URL", "http://3.107.50.181")
WP_USER = os.getenv("WP_USER")
WP_PASSWORD = os.getenv("WP_PASSWORD")
WP_API_URL = f"{WP_BASE_URL}/wp-json/wp/v2"
WP_AUTH = (WP_USER, WP_PASSWORD) if WP_USER and WP_PASSWORD else None

POSTS_DIR = Path(__file__).parent.parent / "blog" / "posts"


# ---------------------------------------------------------------------------
# Markdown → WordPress sync
# ---------------------------------------------------------------------------

def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Parse YAML-style frontmatter and return (meta, body)."""
    meta = {}
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].strip().splitlines():
                if ":" in line:
                    key, _, val = line.partition(":")
                    raw = val.strip().strip('"').strip("'")
                    # Handle list values like [Tips, Analysis]
                    if raw.startswith("[") and raw.endswith("]"):
                        meta[key.strip()] = [v.strip() for v in raw[1:-1].split(",")]
                    else:
                        meta[key.strip()] = raw
            body = parts[2].strip()
    return meta, body


def markdown_to_html(text: str) -> str:
    """Convert markdown to HTML using the markdown library if available."""
    try:
        import markdown
        return markdown.markdown(text, extensions=["tables", "fenced_code"])
    except ImportError:
        # Fallback: wrap paragraphs in <p> tags
        paragraphs = re.split(r"\n\n+", text)
        return "\n".join(f"<p>{p.strip()}</p>" for p in paragraphs if p.strip())


def slug_from_filename(filename: str) -> str:
    """Extract slug from filename like 2026-03-05-opening-round.md"""
    # Remove date prefix (YYYY-MM-DD-) and .md suffix
    name = Path(filename).stem
    match = re.match(r"^\d{4}-\d{2}-\d{2}-(.+)$", name)
    return match.group(1) if match else name


def get_existing_posts() -> dict:
    """Fetch all posts from WordPress, return slug → {id, content} mapping."""
    posts = {}
    page = 1
    while True:
        resp = requests.get(
            f"{WP_API_URL}/posts",
            params={"per_page": 100, "page": page, "status": "any"},
            auth=WP_AUTH,
            timeout=15,
        )
        if resp.status_code == 400:
            break
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        for post in batch:
            posts[post["slug"]] = {
                "id": post["id"],
                "content": post["content"]["rendered"],
            }
        if len(batch) < 100:
            break
        page += 1
    return posts


def ensure_tags(tag_names: list) -> list:
    """Get or create WordPress tags, return list of tag IDs."""
    tag_ids = []
    for name in tag_names:
        resp = requests.get(
            f"{WP_API_URL}/tags",
            params={"search": name},
            auth=WP_AUTH,
            timeout=15,
        )
        resp.raise_for_status()
        results = resp.json()
        if results:
            tag_ids.append(results[0]["id"])
        else:
            create = requests.post(
                f"{WP_API_URL}/tags",
                json={"name": name},
                auth=WP_AUTH,
                timeout=15,
            )
            create.raise_for_status()
            tag_ids.append(create.json()["id"])
    return tag_ids


def sync_local_posts():
    """Push local markdown posts to WordPress, creating or updating as needed."""
    if not POSTS_DIR.exists():
        return

    md_files = sorted(POSTS_DIR.glob("*.md"))
    if not md_files:
        return

    print(f"Syncing {len(md_files)} local post(s) to WordPress...")
    existing = get_existing_posts()

    for md_file in md_files:
        slug = slug_from_filename(md_file.name)
        meta, body = parse_frontmatter(md_file.read_text())
        title = meta.get("title", slug.replace("-", " ").title())
        date = meta.get("date", "")
        tag_names = meta.get("tags", [])
        if isinstance(tag_names, str):
            tag_names = [tag_names]
        excerpt = meta.get("excerpt", "")
        content_html = markdown_to_html(body)
        tag_ids = ensure_tags(tag_names) if tag_names else []

        payload = {
            "title": title,
            "slug": slug,
            "content": content_html,
            "excerpt": excerpt,
            "status": "publish",
            "tags": tag_ids,
        }
        if date:
            payload["date"] = f"{date}T00:00:00"

        if slug not in existing:
            resp = requests.post(
                f"{WP_API_URL}/posts",
                json=payload,
                auth=WP_AUTH,
                timeout=15,
            )
            resp.raise_for_status()
            print(f"  ✅ Published: {title}")
        else:
            wp_post = existing[slug]
            if wp_post["content"].strip() != content_html.strip():
                resp = requests.post(
                    f"{WP_API_URL}/posts/{wp_post['id']}",
                    json=payload,
                    auth=WP_AUTH,
                    timeout=15,
                )
                resp.raise_for_status()
                print(f"  ✏️  Updated: {title}")
            else:
                print(f"  ↩ No changes: {title}")


# ---------------------------------------------------------------------------
# Fetch from WordPress → blog.json
# ---------------------------------------------------------------------------

def fetch_posts() -> list:
    """Fetch all published posts from WordPress REST API."""
    posts = []
    page = 1
    while True:
        resp = requests.get(
            f"{WP_API_URL}/posts",
            params={"per_page": 20, "page": page, "status": "publish", "_embed": 1},
            auth=WP_AUTH,
            timeout=15,
        )
        if resp.status_code == 400:
            break
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        posts.extend(batch)
        if len(batch) < 20:
            break
        page += 1
    return posts


def fetch_tags() -> dict:
    """Return tag_id → name mapping."""
    resp = requests.get(f"{WP_API_URL}/tags", params={"per_page": 100}, auth=WP_AUTH, timeout=15)
    resp.raise_for_status()
    return {t["id"]: t["name"] for t in resp.json()}


def fetch_categories() -> dict:
    """Return category_id → name mapping."""
    resp = requests.get(f"{WP_API_URL}/categories", params={"per_page": 100}, auth=WP_AUTH, timeout=15)
    resp.raise_for_status()
    return {c["id"]: c["name"] for c in resp.json()}


def fetch_comments(post_id: int) -> list:
    """Fetch approved comments for a post."""
    resp = requests.get(
        f"{WP_API_URL}/comments",
        params={"post": post_id, "status": "approve", "per_page": 100},
        auth=WP_AUTH,
        timeout=15,
    )
    resp.raise_for_status()
    return [
        {
            "id": c["id"],
            "author_name": c["author_name"],
            "date": c["date"][:10],
            "content": strip_html(c["content"]["rendered"]),
        }
        for c in resp.json()
    ]


def strip_html(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html).strip()


def generate_blog_data():
    output_path = Path(__file__).parent.parent / "web" / "public" / "blog.json"

    # Step 1: push any new local markdown posts to WordPress
    try:
        sync_local_posts()
    except requests.exceptions.RequestException as e:
        print(f"WARNING: Could not sync local posts: {e}")

    # Step 2: fetch all published posts from WordPress
    print(f"Fetching posts from {WP_BASE_URL}...")
    try:
        wp_posts = fetch_posts()
        tag_map = fetch_tags()
        cat_map = fetch_categories()
    except requests.exceptions.RequestException as e:
        print(f"ERROR: Could not reach WordPress at {WP_BASE_URL}: {e}")
        sys.exit(1)

    print(f"Found {len(wp_posts)} post(s)")

    posts = []
    for wp in wp_posts:
        post_id = wp["id"]
        slug = wp["slug"]
        title = wp["title"]["rendered"]
        date = wp["date"][:10]
        content_html = wp["content"]["rendered"]

        raw_excerpt = wp["excerpt"]["rendered"]
        excerpt = strip_html(raw_excerpt)
        if not excerpt:
            excerpt = strip_html(content_html)[:200] + "..."

        tags = [tag_map[tid] for tid in wp.get("tags", []) if tid in tag_map]
        if not tags:
            tags = [
                cat_map[cid] for cid in wp.get("categories", [])
                if cid in cat_map and cat_map[cid] != "Uncategorized"
            ]

        try:
            comments = fetch_comments(post_id)
        except requests.exceptions.RequestException:
            comments = []

        posts.append({
            "id": post_id,
            "slug": slug,
            "title": title,
            "date": date,
            "tags": tags,
            "excerpt": excerpt,
            "content_html": content_html,
            "link": wp.get("link", ""),
            "comments": comments,
        })
        print(f"  ✅ {date} — {title} ({len(comments)} comment(s))")

    posts.sort(key=lambda p: p["date"], reverse=True)

    output_path.write_text(json.dumps({"posts": posts}, indent=2, ensure_ascii=False))
    print(f"\n✅ blog.json written to {output_path} ({len(posts)} post(s))")


if __name__ == "__main__":
    generate_blog_data()
