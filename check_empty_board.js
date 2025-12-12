// check_empty_board.js

require('dotenv').config();
const { MongoClient } = require('mongodb');

const MONGO_URI = process.env.MONGO_URI; 
const DB_NAME = 'TictactoeRAG';
const COLLECTION_NAME = 'tictactoe_strategies';

async function checkData() {
    let client;
    try {
        client = new MongoClient(MONGO_URI);
        await client.connect();
        const collection = client.db(DB_NAME).collection(COLLECTION_NAME);

        // Find the document where the board_state is all zeros
        const emptyBoardArray = [0, 0, 0, 0, 0, 0, 0, 0, 0];
        
        console.log('Searching for empty board state...');
        
        const doc = await collection.findOne({ board_state: emptyBoardArray });

        if (doc) {
            console.log('\n✅ FOUND EMPTY BOARD DOCUMENT!');
            console.log('--- Document Details ---');
            console.log(`Strategy Text: ${doc.strategy_text}`);
            console.log(`Optimal Move: ${doc.optimal_move_index}`);
            console.log(`Vector Length: ${doc.embedding.length}`);
            console.log('------------------------');
        } else {
            console.error('\n❌ ERROR: Empty board document NOT FOUND in the collection.');
            console.error('This means the indexing script failed to insert the document correctly.');
        }

    } catch (error) {
        console.error('Database Check failed:', error);
    } finally {
        if (client) await client.close();
    }
}

checkData().catch(console.error);