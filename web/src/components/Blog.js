import React, { useState, useEffect } from 'react';
import './Blog.css';

function Blog() {
  const [posts, setPosts] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [expandedSlug, setExpandedSlug] = useState(null);
  const [activeTag, setActiveTag] = useState('All');

  useEffect(() => {
    const WP_API = 'https://cms.footyscience.com/wp-json/wp/v2';
    Promise.all([
      fetch(`${WP_API}/posts?per_page=20&status=publish&_embed=1`).then(r => r.json()),
      fetch(`${WP_API}/tags?per_page=100`).then(r => r.json()),
    ])
      .then(([wpPosts, wpTags]) => {
        const tagMap = Object.fromEntries(wpTags.map(t => [t.id, t.name]));
        const posts = wpPosts.map(wp => ({
          slug: wp.slug,
          title: wp.title.rendered,
          date: wp.date.slice(0, 10),
          tags: (wp.tags || []).map(id => tagMap[id]).filter(Boolean),
          excerpt: wp.excerpt.rendered.replace(/<[^>]+>/g, '').trim(),
          content_html: wp.content.rendered,
        }));
        setPosts(posts);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return <div className="blog-container"><div className="loading">Loading posts...</div></div>;
  }

  if (error || !posts) {
    return (
      <div className="blog-container">
        <p className="blog-empty">No posts available yet. Check back soon!</p>
      </div>
    );
  }

  // Collect unique tags across all posts
  const allTags = ['All', ...Array.from(new Set(posts.flatMap(p => p.tags)))];

  const filtered = activeTag === 'All' ? posts : posts.filter(p => p.tags.includes(activeTag));

  const togglePost = (slug) => {
    setExpandedSlug(prev => prev === slug ? null : slug);
  };

  const formatDate = (dateStr) => {
    if (!dateStr) return '';
    const d = new Date(dateStr);
    return d.toLocaleDateString('en-AU', { year: 'numeric', month: 'long', day: 'numeric' });
  };

  return (
    <div className="blog-container">
      <div className="blog-header">
        <h1>Blog</h1>
        <p className="subtitle">Weekly tips, round previews and model insights</p>
      </div>

      <div className="blog-tag-filter">
        {allTags.map(tag => (
          <button
            key={tag}
            className={`blog-tag-btn ${activeTag === tag ? 'active' : ''}`}
            onClick={() => setActiveTag(tag)}
          >
            {tag}
          </button>
        ))}
      </div>

      {filtered.length === 0 ? (
        <p className="blog-empty">No posts with tag "{activeTag}".</p>
      ) : (
        <div className="blog-post-list">
          {filtered.map(post => (
            <div key={post.slug} className="blog-post-item">
              <div
                className="blog-post-header"
                onClick={() => togglePost(post.slug)}
              >
                <div className="blog-post-title-row">
                  <h2 className="blog-post-title">{post.title}</h2>
                  <span className="blog-expand-icon">
                    {expandedSlug === post.slug ? '▲' : '▼'}
                  </span>
                </div>
                <div className="blog-post-meta">
                  <span className="blog-post-date">{formatDate(post.date)}</span>
                  <div className="blog-post-tags">
                    {post.tags.map(tag => (
                      <span key={tag} className="blog-tag-pill">{tag}</span>
                    ))}
                  </div>
                </div>
                {expandedSlug !== post.slug && (
                  <p className="blog-post-excerpt">{post.excerpt}</p>
                )}
              </div>

              {expandedSlug === post.slug && (
                <div
                  className="blog-post-body"
                  dangerouslySetInnerHTML={{ __html: post.content_html }}
                />
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

export default Blog;
