#!/bin/bash
# Start the AFL Predictions Web Dashboard
# This script starts both the Flask API and React development server

set -e

echo "=== Starting AFL Predictions Dashboard ==="
echo ""

# Check if Flask is installed
if ! python3 -c "import flask" 2>/dev/null; then
    echo "❌ Flask is not installed. Installing..."
    pip3 install --break-system-packages flask flask-cors
fi

echo "✅ Starting Flask API on port 5001..."
python3 api/app.py --port 5001 &
API_PID=$!
echo "   API PID: $API_PID"

# Wait for API to start
echo "   Waiting for API to be ready..."
sleep 3

# Test API
if curl -s http://localhost:5001/api/health > /dev/null; then
    echo "✅ API is ready!"
else
    echo "❌ API failed to start"
    kill $API_PID 2>/dev/null || true
    exit 1
fi

echo ""
echo "✅ Starting React development server..."
cd web
npm start &
REACT_PID=$!
echo "   React PID: $REACT_PID"

echo ""
echo "=== Dashboard Started Successfully ==="
echo ""
echo "API:   http://localhost:5001"
echo "Web:   http://localhost:3000"
echo ""
echo "To stop: kill $API_PID $REACT_PID"
echo ""

# Wait for both processes
wait
