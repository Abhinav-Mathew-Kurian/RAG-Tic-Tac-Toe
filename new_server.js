// server.js - Express server with Base Model + RAG Model
require('dotenv').config();
const express = require('express');
const tf = require('@tensorflow/tfjs-node');
const path = require('path');
const fs = require('fs');
const { MongoClient } = require('mongodb');
const { GoogleGenAI } = require('@google/genai');
const { pipeline } = require('@xenova/transformers');

const app = express();
const PORT = 3000;

// Store models
const models = {
  base: null,      // Neural network model
  rag: 'available' // RAG model (doesn't need loading)
};

let currentModel = 'base'; // Default model

// RAG Configuration
const ai = new GoogleGenAI({});
const MONGO_URI = process.env.MONGO_URI;
const DB_NAME = 'TictactoeRAG';
const COLLECTION_NAME = 'tictactoe_strategies';
const INDEX_NAME = 'rag_local_vector_index';
const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2';

// Middleware
app.use(express.json());
app.use(express.static('public'));

// Load the base model
async function loadModels() {
  console.log('\n🤖 Loading AI Models...\n');
  
  // Load base neural network model
  try {
    if (fs.existsSync('./models/base/model.json')) {
      models.base = await tf.loadLayersModel('file://./models/base/model.json');
      console.log('✓ Base Model (Neural Network) loaded from ./models/base/');
    } else if (fs.existsSync('./models/easy/model.json')) {
      models.base = await tf.loadLayersModel('file://./models/easy/model.json');
      console.log('✓ Base Model loaded from ./models/easy/');
    } else if (fs.existsSync('./tictactoe-model/model.json')) {
      models.base = await tf.loadLayersModel('file://./tictactoe-model/model.json');
      console.log('✓ Base Model loaded from default location');
    }
  } catch (error) {
    console.error('⚠ Error loading Base model:', error.message);
  }
  
  // Check RAG requirements
  if (MONGO_URI && process.env.GEMINI_API_KEY) {
    console.log('✓ RAG Model (Gemini + Vector DB) ready');
  } else {
    console.log('⚠ RAG Model unavailable - Missing MONGO_URI or GEMINI_API_KEY');
    models.rag = null;
  }
  
  if (!models.base && !models.rag) {
    console.error('\n❌ No models available!');
    process.exit(1);
  }
  
  console.log(`\n🎯 Current Model: ${currentModel.toUpperCase()}\n`);
}

// Helper: Canonicalize board for RAG
function canonicalizeBoard(board) {
  // Convert board array to canonical string format
  // board: [1, -1, 0, ...] → "1-10..."
  return board.map(cell => cell.toString()).join('');
}

// Helper: Hybrid retrieval for RAG
async function hybridRetrieval(collection, canonicalBoard, queryVector, INDEX_NAME) {
  let results = [];
  
  // 1. Exact match
  if (canonicalBoard) {
    const boardArray = canonicalBoard.split('').map(c => {
      if (c === '-') return null; // Handle "-1" parsing
      return parseInt(c);
    }).filter(n => n !== null);
    
    // Reconstruct proper array handling -1
    const properArray = [];
    let i = 0;
    while (i < canonicalBoard.length) {
      if (canonicalBoard[i] === '-' && i + 1 < canonicalBoard.length) {
        properArray.push(-1);
        i += 2;
      } else {
        properArray.push(Number(canonicalBoard[i]));
        i++;
      }
    }
    
    if (properArray.length === 9) {
      const exactDoc = await collection.findOne({ board_state: properArray });
      
      if (exactDoc) {
        results.push({
          strategy_text: exactDoc.strategy_text,
          score: 1.0,
          source: 'exact'
        });
      }
    }
  }

  // 2. Vector search
  const vectorResults = await collection.aggregate([
    {
      $vectorSearch: {
        index: INDEX_NAME,
        path: 'embedding',
        queryVector: queryVector,
        numCandidates: 100,
        limit: 5
      }
    },
    {
      $project: {
        _id: 0,
        strategy_text: 1,
        board_state: 1,
        score: { $meta: 'vectorSearchScore' }
      }
    }
  ]).toArray();

  const exactMatchText = results.length > 0 ? results[0].strategy_text : null;
  
  for (const r of vectorResults) {
    if (r.strategy_text !== exactMatchText) {
      results.push({ 
        strategy_text: r.strategy_text, 
        score: r.score, 
        source: 'vector',
        board_state: r.board_state 
      });
    }
  }

  return results.sort((a, b) => b.score - a.score).slice(0, 5);
}

// RAG prediction function
async function predictMoveRAG(board) {
  let client;
  try {
    // 1. Determine whose turn it is
    const xCount = board.filter(cell => cell === 1).length;
    const oCount = board.filter(cell => cell === -1).length;
    const currentPlayer = xCount === oCount ? 1 : -1; // If equal, X's turn; otherwise O's turn
    const playerSymbol = currentPlayer === 1 ? 'X' : 'O';
    
    // 2. Create board representation
    const boardStr = board.map(cell => {
      if (cell === 1) return 'X';
      if (cell === -1) return 'O';
      return '_';
    }).join('');
    
    const canonicalBoard = canonicalizeBoard(board);
    const queryText = `Board State: ${canonicalBoard}. Player ${currentPlayer === 1 ? '1 (X)' : '-1 (O)'}'s turn. Find the optimal move.`;
    
    // 2. Generate embedding
    const extractor = await pipeline('feature-extraction', EMBEDDING_MODEL);
    const output = await extractor(queryText, { pooling: 'mean', normalize: true });
    const queryVector = Array.from(output.data);
    
    // 3. Connect to MongoDB
    client = new MongoClient(MONGO_URI);
    await client.connect();
    const collection = client.db(DB_NAME).collection(COLLECTION_NAME);

    // 4. Hybrid retrieval
    const contextResults = await hybridRetrieval(collection, canonicalBoard, queryVector, INDEX_NAME);

    if (contextResults.length === 0) {
      throw new Error('No relevant strategies found in database');
    }
    
    // 5. Format context for LLM
    const context = contextResults.map(doc => doc.strategy_text).join('\n---\n');
    
    const finalPrompt = `You are an expert Tic-Tac-Toe strategist.

RETRIEVED MINIMAX STRATEGIES:
${context}

CURRENT BOARD:
${boardStr.slice(0, 3)}
${boardStr.slice(3, 6)}
${boardStr.slice(6, 9)}

Board array: [${board.join(', ')}]
Current turn: Player ${currentPlayer} (${playerSymbol})

IMPORTANT:
- Player 1 (value: 1) is X
- Player -1 (value: -1) is O
- You are playing as Player ${currentPlayer} (${playerSymbol})
- Return ONLY a JSON object with this exact format:
{
  "move": <position_number>,
  "reasoning": "<brief explanation>"
}
- Position numbers are 0-8 (top-left to bottom-right, row by row)
- Choose an EMPTY position (value 0 in the array)

Answer:`;
    
    // 6. Call Gemini with retry logic (using working free tier models)
    // Priority: models most likely to have free quota available
    const modelsList = ['gemini-2.5-flash', 'gemini-flash', 'gemini-2.0-flash-exp'];
    let response;
    let retries = 3;
    let delay = 1000;
    
    for (let modelIdx = 0; modelIdx < modelsList.length; modelIdx++) {
      const modelName = modelsList[modelIdx];
      
      for (let i = 0; i < retries; i++) {
        try {
          console.log(`   -> Trying model: ${modelName}`);
          response = await ai.models.generateContent({
            model: modelName,
            contents: finalPrompt,
          });
          console.log(`   ✅ Success with ${modelName}`);
          break; // Success, exit retry loop
        } catch (error) {
          console.log(`   ⚠️  ${modelName} attempt ${i+1} failed:`, error.message);
          if (error.status === 429 && i < retries - 1) {
            // Rate limit hit, wait and retry
            const waitTime = delay * Math.pow(2, i);
            console.log(`   ⏳ Retrying in ${waitTime/1000}s...`);
            await new Promise(resolve => setTimeout(resolve, waitTime));
          } else if (error.status === 404) {
            // Model not found, try next model
            console.log(`   ⚠️  Model not available, trying next...`);
            break;
          } else if (error.status === 429 && modelIdx < modelsList.length - 1) {
            // Out of retries, try next model
            console.log(`   ⚠️  Rate limit exhausted, trying next model...`);
            break;
          } else if (i === retries - 1 && modelIdx === modelsList.length - 1) {
            throw error; // Last attempt on last model
          }
        }
      }
      
      if (response) break; // Got a successful response
    }
    
    if (!response) {
      throw new Error('All Gemini models unavailable');
    }

    // 7. Parse response
    const responseText = response.text.trim();
    
    // Try to extract JSON
    let jsonMatch = responseText.match(/\{[\s\S]*\}/);
    if (!jsonMatch) {
      // Fallback: try to extract move number
      const moveMatch = responseText.match(/position\s*(\d)/i) || responseText.match(/move\s*(\d)/i);
      if (moveMatch) {
        return {
          move: parseInt(moveMatch[1]),
          reasoning: responseText,
          fullResponse: responseText
        };
      }
      throw new Error('Could not parse move from response');
    }
    
    const result = JSON.parse(jsonMatch[0]);
    
    // Validate move
    if (typeof result.move !== 'number' || result.move < 0 || result.move > 8) {
      throw new Error('Invalid move position');
    }
    
    if (board[result.move] !== 0) {
      throw new Error('Position already occupied');
    }
    
    return {
      move: result.move,
      reasoning: result.reasoning || responseText,
      fullResponse: responseText
    };
    
  } finally {
    if (client) await client.close();
  }
}

// Neural network prediction function
function predictMoveNN(board) {
  const model = models.base;
  
  if (!model) {
    throw new Error('Neural network model not loaded');
  }
  
  const input = tf.tensor2d([board], [1, 9]);
  const prediction = model.predict(input);
  const probabilities = prediction.dataSync();
  
  const availableMoves = board
    .map((cell, idx) => cell === 0 ? idx : -1)
    .filter(idx => idx !== -1);
  
  const validMoves = availableMoves.map(idx => ({
    move: idx,
    probability: probabilities[idx]
  }));
  
  validMoves.sort((a, b) => b.probability - a.probability);
  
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

// Get available models
app.get('/api/models', (req, res) => {
  const availableModels = Object.keys(models).filter(key => models[key] !== null);
  res.json({
    available: availableModels,
    current: currentModel
  });
});

// Switch model
app.post('/api/switch-model', (req, res) => {
  const { model } = req.body;
  
  if (!models[model]) {
    return res.status(400).json({ 
      error: `Model "${model}" not available.`,
      available: Object.keys(models).filter(key => models[key] !== null)
    });
  }
  
  currentModel = model;
  console.log(`🔄 Switched to ${model.toUpperCase()} model`);
  
  res.json({ 
    success: true, 
    currentModel: model 
  });
});

// Make AI move
app.post('/api/move', async (req, res) => {
  try {
    const { board } = req.body;
    
    if (!board || board.length !== 9) {
      return res.status(400).json({ error: 'Invalid board state' });
    }
    
    const winner = checkWinner(board);
    if (winner !== null) {
      return res.json({ move: null, winner });
    }
    
    let move, reasoning, fullResponse;
    
    // Use appropriate model
    if (currentModel === 'rag') {
      const result = await predictMoveRAG(board);
      move = result.move;
      reasoning = result.reasoning;
      fullResponse = result.fullResponse;
    } else {
      move = predictMoveNN(board);
    }
    
    // Make the move
    const newBoard = [...board];
    newBoard[move] = -1; // AI is -1 (O)
    
    const newWinner = checkWinner(newBoard);
    
    res.json({
      move,
      board: newBoard,
      winner: newWinner,
      model: currentModel,
      reasoning: reasoning,
      fullResponse: fullResponse
    });
    
  } catch (error) {
    console.error('Error:', error);
    res.status(500).json({ 
      error: 'Internal server error',
      details: error.message 
    });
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
    Object.keys(models).forEach(key => {
      if (models[key]) {
        const desc = key === 'base' 
          ? 'Neural Network (21K samples)' 
          : 'RAG + Gemini (Vector DB)';
        console.log(`  ✓ ${key} - ${desc}`);
      }
    });
    console.log('\nOpen your browser and start playing!\n');
  });
});