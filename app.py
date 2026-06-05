import os
import uuid
import sqlite3
from flask import Flask, render_template, request, session, jsonify, redirect, url_for
from lib.database import init_db, get_db_path, get_all_products, get_product_by_id, add_feedback, get_user_feedback, get_user_profile_vector
from lib.helpers import compute_tfidf_vectors, recommend

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# Ensure database is initialized
db_path = get_db_path()
init_db(db_path)

@app.before_request
def ensure_user():
    if 'user_id' not in session:
        session['user_id'] = str(uuid.uuid4())

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend_route():
    # Gather user inputs
    values = request.form.getlist('values')  # e.g. ['carbon_footprint','packaging']
    budget = request.form.get('budget', 'any')
    lifestyle = request.form.getlist('lifestyle')  # e.g. ['vegan','minimalist']
    
    # Build query vector (dimensions: all possible tags)
    # We'll use the same tag vocabulary as our products
    all_tags = ['carbon_footprint','water_usage','packaging','labor_practices','budget','vegan','organic','local','plastic_free','fair_trade','energy_efficient','recycled']
    query_vector = {tag: 1.0 if tag in values else 0.0 for tag in all_tags}
    # Also incorporate lifestyle tags
    for ls in lifestyle:
        if ls in all_tags:
            query_vector[ls] = 1.0
    
    # Get products from DB
    products = get_all_products(db_path)
    
    # Compute TF-IDF vectors for product descriptions (or tags)
    # We'll treat each product's tags as terms, but also incorporate description text for TF-IDF.
    # For simplicity, we'll use tags as terms and compute IDF from tag occurrences.
    tfidf_vectors, idf = compute_tfidf_vectors(products)
    
    # Get user feedback profile (vector adjustments)
    user_id = session['user_id']
    feedback_vector = get_user_profile_vector(db_path, user_id, all_tags)
    
    # Combine query with feedback profile (weighted)
    alpha = 0.7  # weight for query vs feedback
    combined_vector = {}
    for tag in all_tags:
        combined_vector[tag] = alpha * query_vector.get(tag, 0.0) + (1 - alpha) * feedback_vector.get(tag, 0.0)
    
    # Run recommendation
    recommendations = recommend(products, tfidf_vectors, combined_vector, top_n=10)
    
    # Store results in session for feedback
    session['last_recommendations'] = [r['id'] for r in recommendations]
    
    return render_template('index.html', recommendations=recommendations, values=values, budget=budget, lifestyle=lifestyle)

@app.route('/feedback', methods=['POST'])
def feedback_route():
    product_id = request.form.get('product_id')
    rating = request.form.get('rating')  # 'like' or 'dislike'
    if not product_id or not rating:
        return jsonify({'error': 'Missing product_id or rating'}), 400
    user_id = session['user_id']
    add_feedback(db_path, user_id, int(product_id), 1 if rating == 'like' else -1)
    return jsonify({'success': True})

@app.route('/regenerate', methods=['POST'])
def regenerate_route():
    # Shuffle the last recommendations slightly or re-run with different seed?
    # For simplicity, re-run with same inputs but add randomness to query vector
    # We'll just redirect back to / with a random perturbation (not implemented fully)
    # Instead, we can just return to index with a message to resubmit.
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)
# not sure why
# fix later
# fix later
# trying
