// query_rag.js

require('dotenv').config();
const { MongoClient } = require('mongodb');
const { GoogleGenAI } = require('@google/genai');
const { pipeline } = require('@xenova/transformers');

// --- CONFIGURATION ---
const ai = new GoogleGenAI({});
const MONGO_URI = process.env.MONGO_URI; 
const DB_NAME = 'TictactoeRAG';
const COLLECTION_NAME = 'tictactoe_strategies';
const INDEX_NAME = 'rag_local_vector_index';
const EMBEDDING_MODEL = 'Xenova/all-MiniLM-L6-v2'; 


// --- HELPER FUNCTION: 1. STANDARD BOARD FORMAT (FINAL VERSION) ---
function canonicalizeBoard(query) {
    // Extract only board-relevant characters: X, O, and empty markers
    const upperQuery = query.toUpperCase();
    
    // Find sequences that look like boards
    const boardPattern = /([XO_\.\-\s0]{9,})/g;
    const matches = upperQuery.match(boardPattern);
    
    if (!matches) {
        console.log(`   ⚠️  Warning: No board pattern found in "${query}"`);
        return null;
    }
    
    // Take the last match (board usually at end)
    let rawBoard = matches[matches.length - 1];
    
    // Extract exactly 9 cells
    let cells = [];
    
    for (let i = 0; i < rawBoard.length && cells.length < 9; i++) {
        const char = rawBoard[i];
        
        if (char === 'X') {
            cells.push('X');
        } else if (char === 'O') {
            cells.push('O');
        } else if (char === '_' || char === '.' || char === '-' || char === ' ' || char === '0') {
            cells.push('E'); // Empty
        }
        // Skip any other characters
    }
    
    if (cells.length !== 9) {
        console.log(`   ⚠️  Warning: Parsed ${cells.length} cells, need 9. Try: "XO.OXX.O.." or "XO_OXX_O__"`);
        return null;
    }
    
    const cleanBoard = cells.join('');
    
    // Convert to numeric: X=1, O=-1, E=0
    const canonical = cleanBoard
        .replace(/X/g, '1')
        .replace(/O/g, '-1')
        .replace(/E/g, '0');
    
    console.log(`   -> Parsed board: "${cleanBoard}" → "${canonical}"`);
    return canonical;
}
// --- END HELPER FUNCTION ---


// --- HELPER FUNCTION: 2. HYBRID RETRIEVAL ---
async function hybridRetrieval(collection, canonicalBoard, queryVector, INDEX_NAME) {
    let results = [];
    
    // 1. Attempt Exact Match
    if (canonicalBoard) {
        // Convert canonical string to array: "1-010-11-10" → [1, -1, 0, 1, 0, -1, 1, 1, -1]
        const boardArray = [];
        let i = 0;
        while (i < canonicalBoard.length) {
            if (canonicalBoard[i] === '-' && i + 1 < canonicalBoard.length) {
                // This is "-1"
                boardArray.push(-1);
                i += 2;
            } else {
                // This is "0" or "1"
                boardArray.push(Number(canonicalBoard[i]));
                i++;
            }
        }
        
        if (boardArray.length === 9) {
            console.log(`   -> Searching for exact match: [${boardArray.join(', ')}]`);
            const exactDoc = await collection.findOne({ board_state: boardArray });
            
            if (exactDoc) {
                console.log('   ✅ EXACT MATCH FOUND! (Score: 1.000)');
                results.push({
                    strategy_text: exactDoc.strategy_text,
                    score: 1.0,
                    source: 'exact'
                });
            } else {
                console.log('   ⚠️  No exact match found. Falling back to vector search...');
            }
        }
    }

    // 2. Add Vector Search Results
    const vectorResults = await collection.aggregate([
        {
            $vectorSearch: {
                index: INDEX_NAME,
                path: 'embedding',
                queryVector: queryVector,
                numCandidates: 100,
                limit: 10
            }
        },
        {
            $project: {
                _id: 0,
                strategy_text: 1,
                board_state: 1, // Include for debugging
                score: { $meta: 'vectorSearchScore' }
            }
        }
    ]).toArray();

    // Add vector results, filtering duplicates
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
// --- END HYBRID RETRIEVAL ---


async function queryRAG(userQuery) {
    if (!MONGO_URI || !process.env.GEMINI_API_KEY) {
        console.error("❌ ERROR: Please ensure MONGO_URI and GEMINI_API_KEY are set in your .env file.");
        return;
    }

    let client;
    try {
        console.log(`\n1. Generating query embedding locally for: "${userQuery}"`);
        
        // 1. Parse and canonicalize the board
        const canonicalBoard = canonicalizeBoard(userQuery);
        
        // 2. Create embedding query
        const extractor = await pipeline('feature-extraction', EMBEDDING_MODEL);
        let finalQueryText = userQuery;
        
        if (canonicalBoard) {
            finalQueryText = `Board State: ${canonicalBoard}. Player 1's turn. Find the optimal move.`;
            console.log(`   -> Embedding query: "${finalQueryText}"`);
        }
        
        const output = await extractor(finalQueryText, { pooling: 'mean', normalize: true });
        const queryVector = Array.from(output.data);
        
        // 3. Connect to MongoDB
        client = new MongoClient(MONGO_URI);
        await client.connect();
        const collection = client.db(DB_NAME).collection(COLLECTION_NAME);

        // 4. Hybrid Retrieval
        console.log('\n2. Executing hybrid retrieval (exact match + vector search)...');
        const contextResults = await hybridRetrieval(collection, canonicalBoard, queryVector, INDEX_NAME);

        if (contextResults.length === 0) {
             return console.log("\n❌ No relevant strategic context found.");
        }
        
        // 5. Debug: Show what was retrieved
        console.log(`\n3. Retrieved ${contextResults.length} strategies:`);
        contextResults.forEach((doc, idx) => {
            console.log(`   ${idx + 1}. [${doc.source}] Score: ${doc.score.toFixed(3)} | Board: [${doc.board_state?.join(', ') || 'N/A'}]`);
        });
        
        // 6. Format context for LLM
        const context = contextResults.map(doc => doc.strategy_text).join('\n---\n');
        
        const finalPrompt = `
You are an expert Tic-Tac-Toe strategist.

RETRIEVED MINIMAX STRATEGIES:
${context}

USER QUESTION: ${userQuery}

Instructions:
- If the exact board state is in the retrieved context, provide the optimal move
- If only similar positions are available, use Minimax logic to infer the best move
- Format: "The best move is position [number] because [brief reason]"
- Positions are numbered 0-8 (top-left to bottom-right, row by row)

Answer:`;
        
        // 7. Call Gemini with retry logic
        console.log('\n4. Sending prompt to Gemini...');
        
        let response;
        let retries = 3;
        let delay = 1000; // Start with 1 second
        
        // Try multiple models in order of preference (highest free tier limits first)
        const models = ['gemini-flash-1.5', 'gemini-2.5-flash', 'gemini-flash'];
        
        for (let modelIdx = 0; modelIdx < models.length; modelIdx++) {
            const modelName = models[modelIdx];
            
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
                    if (error.status === 429 && i < retries - 1) {
                        // Rate limit hit, wait and retry
                        const waitTime = delay * Math.pow(2, i);
                        console.log(`   ⏳ Rate limit on ${modelName}. Retrying in ${waitTime/1000}s...`);
                        await new Promise(resolve => setTimeout(resolve, waitTime));
                    } else if (error.status === 404) {
                        // Model not found, try next model
                        console.log(`   ⚠️  Model ${modelName} not available, trying next...`);
                        break;
                    } else if (error.status === 429 && modelIdx < models.length - 1) {
                        // Out of retries, try next model
                        console.log(`   ⚠️  Rate limit on ${modelName}, trying next model...`);
                        break;
                    } else {
                        throw error; // Re-throw if unrecoverable
                    }
                }
            }
            
            if (response) break; // Got a successful response
        }
        
        if (!response) {
            throw new Error('All models exhausted or rate limited');
        }

        console.log('\n--- 🤖 RAG Final Answer ---');
        console.log(response.text);
        console.log('---------------------------');

    } catch (error) {
        console.error('❌ RAG Query failed:', error);
    } finally {
        if (client) await client.close();
    }
}

// Get the query from command line arguments
const query = process.argv[2] || "What is the optimal move for player X when the board is empty?";
queryRAG(query).catch(console.error);