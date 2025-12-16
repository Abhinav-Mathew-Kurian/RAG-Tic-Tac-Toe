// server.js - Express server with only 1 AI Model (Base)
const express = require('express');
const tf = require('@tensorflow/tfjs-node');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = 3000;

// Store only the base model
const models = {
  base: null,      // 85% base model (21K samples)
};

let currentModel = 'base'; // Default model (and only model)

// Middleware
app.use(express.json());
app.use(express.static('public'));

// Load the base model only
async function loadModels() {
  console.log('\n🤖 Loading AI Models...\n');
  
  // Try to load base model
  try {
    if (fs.existsSync('./models/base/model.json')) {
      models.base = await tf.loadLayersModel('file://./models/base/model.json');
      console.log('✓ Base Model (85% - 21K samples) loaded from ./models/base/');
    } else if (fs.existsSync('./models/easy/model.json')) {
      models.base = await tf.loadLayersModel('file://./models/easy/model.json');
      console.log('✓ Base Model (85%) loaded from ./models/easy/');
    } else if (fs.existsSync('./tictactoe-model/model.json')) {
      models.base = await tf.loadLayersModel('file://./tictactoe-model/model.json');
      console.log('✓ Base Model (85%) loaded from default location (./tictactoe-model/)');
    }
  } catch (error) {
    console.error('⚠ Error loading Base model:', error.message);
  }
  
  // Check if the base model was successfully loaded
  if (!models.base) {
    console.error('\n❌ No models found! The Base model is required.');
    console.log('\nRun the training command:');
    console.log('  node train.js                              (Base model)\n');
    process.exit(1);
  }
  
  // Since we only have 'base', currentModel remains 'base'
  console.log(`\n🎯 Current Model: ${currentModel.toUpperCase()}\n`);
}

// AI prediction function
function predictMove(board) {
  // Since we only have one model, we can directly use models.base
  const model = models.base;
  
  if (!model) {
    // This should ideally not happen if loadModels was successful
    throw new Error(`Model "${currentModel}" not loaded`);
  }
  
  // Convert board to tensor
  const input = tf.tensor2d([board], [1, 9]);
  
  // Get prediction
  const prediction = model.predict(input);
  const probabilities = prediction.dataSync();
  
  // Get available moves
  const availableMoves = board
    .map((cell, idx) => cell === 0 ? idx : -1)
    .filter(idx => idx !== -1);
  
  // Filter predictions to only available moves
  const validMoves = availableMoves.map(idx => ({
    move: idx,
    probability: probabilities[idx]
  }));
  
  // Sort by probability and pick best move
  validMoves.sort((a, b) => b.probability - a.probability);
  
  // Clean up tensors
  input.dispose();
  prediction.dispose();
  
  return validMoves[0].move;
}

// Check winner
function checkWinner(board) {
  const lines = [
    [0, 1, 2], [3, 4, 5], [6, 7, 8],
    [0, 3, 6], [1, 4, 7], [2, 5, 8],
    [0, 4, 8], [2, 4, 6]
  ];

  for (const [a, b, c] of lines) {
    if (board[a] !== 0 && board[a] === board[b] && board[a] === board[c]) {
      return board[a];
    }
  }

  return board.includes(0) ? null : 0;
}

// API Routes

// Get available models - now only returns 'base'
app.get('/api/models', (req, res) => {
  const availableModels = Object.keys(models).filter(key => models[key] !== null);
  res.json({
    available: availableModels,
    current: currentModel
  });
});

// Switch model - this route is effectively useless now but kept for structure
app.post('/api/switch-model', (req, res) => {
  const { model } = req.body;
  
  if (model !== 'base' || !models.base) {
    return res.status(400).json({ 
      error: `Model "${model}" not available. Only 'base' is loaded.`,
      available: ['base']
    });
  }
  
  // currentModel is already 'base'
  console.log(`🔄 Confirmed ${model.toUpperCase()} model is in use`);
  
  res.json({ 
    success: true, 
    currentModel: model 
  });
});

// Make AI move
app.post('/api/move', (req, res) => {
  try {
    const { board } = req.body;
    
    if (!board || board.length !== 9) {
      return res.status(400).json({ error: 'Invalid board state' });
    }
    
    // Check if game is already over
    const winner = checkWinner(board);
    if (winner !== null) {
      return res.json({ move: null, winner });
    }
    
    // Get AI move
    const move = predictMove(board);
    
    // Make the move
    const newBoard = [...board];
    newBoard[move] = -1; // AI is -1 (O)
    
    // Check winner after AI move
    const newWinner = checkWinner(newBoard);
    
    res.json({
      move,
      board: newBoard,
      winner: newWinner,
      model: currentModel
    });
    
  } catch (error) {
    console.error('Error:', error);
    res.status(500).json({ error: 'Internal server error' });
  }
});

app.get('/api/health', (req, res) => {
  res.json({ 
    status: 'ok',
    currentModel,
    modelsLoaded: Object.keys(models).filter(key => models[key] !== null)
  });
});

// Serve the game
app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Start server
loadModels().then(() => {
  app.listen(PORT, () => {
    console.log(`🎮 Tic-Tac-Toe AI Server running at http://localhost:${PORT}`);
    console.log(`📊 Current Model: ${currentModel.toUpperCase()}`);
    console.log('\nAvailable models:');
    // Only base model will be listed
    Object.keys(models).forEach(key => {
      if (models[key]) {
        console.log(`  ✓ ${key} - Base (21K samples - Self-play)`);
      }
    });
    console.log('\nOpen your browser and start playing!\n');
  });
});