// indexing_script.js

require('dotenv').config();
const { MongoClient } = require('mongodb');
const { pipeline } = require('@xenova/transformers');
const fs = require('fs');

// --- Import Necessary Logic from train.js ---
const { 
    TicTacToe, 
    generatePerfectTrainingData,
} = require('./train');


// --- RAG SPECIFIC CONFIGURATION ---
const MONGO_URI = process.env.MONGO_URI; 
const DB_NAME = 'TictactoeRAG';
const COLLECTION_NAME = 'tictactoe_strategies';
const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2'; 
const EMBEDDING_DIM = 384; 


async function describeOptimalMove(board, optimalMove, player) {
    const symbol = player === 1 ? 'X' : 'O';
    // Instantiate TicTacToe only if it's a class
    const game = new TicTacToe(board); 
    const minimaxScore = game.minimax(player); 

    let analysis = `Board State: ${board.join('')}. Player ${symbol}'s turn. Minimax Score: ${minimaxScore}. `;

    if (minimaxScore >= 10) {
        analysis += `The best move is at index ${optimalMove}. This is a forced win.`;
    } else if (minimaxScore === 0) {
        analysis += `The optimal move is at index ${optimalMove}. This move guarantees a draw against perfect play.`;
    } else {
        analysis += `The best move is at index ${optimalMove}, chosen for best defensive play.`;
    }
    return analysis;
}


async function generateAndIndex() {
    console.log(`\nStarting RAG Indexing Process (Model: ${EMBEDDING_MODEL})`);
    
    // 1. Initialize local embedding pipeline
    const extractor = await pipeline(
        'feature-extraction', 
        EMBEDDING_MODEL
    );

    // 2. Generate Text Documents
    console.log('2. Generating perfect Minimax strategies from train.js...');
    const rawData = generatePerfectTrainingData(); 
    
    if (rawData.length === 0) {
        console.error("❌ ERROR: Data generation failed. Check Minimax logic in train.js.");
        return;
    }

    // 3. Generate Embeddings (The local, free step)
    console.log(`3. Generating ${rawData.length.toLocaleString()} embeddings locally...`);
    const documents = [];

    // --- FIX START: Explicitly add the empty board state ---
    const emptyBoard = Array(9).fill(0); // [0, 0, 0, 0, 0, 0, 0, 0, 0]
    const optimalFirstMove = 4; // Center position (index 4) is universally optimal
    
    console.log('   -> Adding explicit empty board state (Minimax Optimal Move: Center)');

    const emptyStrategyText = await describeOptimalMove(emptyBoard, optimalFirstMove, 1);
    const emptyOutput = await extractor(emptyStrategyText, { pooling: 'mean', normalize: true });
    const emptyEmbedding = Array.from(emptyOutput.data);

    documents.push({
        strategy_text: emptyStrategyText,
        board_state: emptyBoard,
        optimal_move_index: optimalFirstMove,
        embedding: emptyEmbedding 
    });
    // --- FIX END ---
    

    // Process the rest of the recursively generated data
    for (const d of rawData) {
        // We skip processing the empty board state from rawData 
        // if its move index is 4 to prevent unnecessary duplication, 
        // though the vector search is robust enough to handle it.
        const isInitialState = d.board.every(cell => cell === 0) && d.move === 4;
        if (isInitialState) continue; 
        
        const strategyText = await describeOptimalMove(d.board, d.move, 1);
        
        // Generate the 384-dimensional vector locally
        const output = await extractor(strategyText, { pooling: 'mean', normalize: true });
        const embedding = Array.from(output.data);

        documents.push({
            strategy_text: strategyText,
            board_state: d.board,
            optimal_move_index: d.move,
            embedding: embedding 
        });
    }

    // 4. Upload to MongoDB Atlas
    let client;
    try {
        client = new MongoClient(MONGO_URI);
        await client.connect();
        const collection = client.db(DB_NAME).collection(COLLECTION_NAME);
        
        // Clear old data and insert new vectors
        await collection.deleteMany({});
        const result = await collection.insertMany(documents);
        
        console.log(`\n✅ Successfully indexed ${result.insertedCount.toLocaleString()} documents with local vectors into MongoDB.`);
        console.log('--- NEXT STEP: TEST THE RAG QUERY AGAIN ---');
        
    } catch (error) {
        console.error('❌ MongoDB Indexing failed:', error);
    } finally {
        if (client) await client.close();
    }
}

generateAndIndex().catch(console.error);