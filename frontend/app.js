document.addEventListener('DOMContentLoaded', ()=>{
    lucide.createIcons();

    const API=window.location.origin;

    let currentTab='workspace';
    let docList=[];
    let goldenData=[];
    let lastResults=null;

    // dom refs
    const navItems=document.querySelectorAll('.nav-item');
    const tabContents=document.querySelectorAll('.tab-content');

    const sliderDense=document.getElementById('slider-dense');
    const sliderSparse=document.getElementById('slider-sparse');
    const valDense=document.getElementById('val-dense');
    const valSparse=document.getElementById('val-sparse');
    const chkReranker=document.getElementById('chk-reranker');
    const queryInput=document.getElementById('query-input');
    const btnSubmit=document.getElementById('btn-submit-query');
    const loader=document.getElementById('loader');
    const queryResults=document.getElementById('query-results');

    const dropZone=document.getElementById('drop-zone');
    const fileInput=document.getElementById('file-input');
    const selectStrategy=document.getElementById('select-strategy');
    const ingestFeedback=document.getElementById('ingest-feedback');

    const answerContent=document.getElementById('answer-content');
    const auditorSummary=document.getElementById('auditor-summary');
    const tabBtns=document.querySelectorAll('.tab-btn');
    const tabPanes=document.querySelectorAll('.tab-pane');
    const denseContainer=document.getElementById('dense-chunks-container');
    const sparseContainer=document.getElementById('sparse-chunks-container');
    const fusionContainer=document.getElementById('fusion-chunks-container');
    const finalContainer=document.getElementById('final-chunks-container');

    const btnRunEval=document.getElementById('btn-run-eval');
    const btnCompare=document.getElementById('btn-compare-strategies');
    const compareLoader=document.getElementById('strategy-compare-loader');
    const compareResults=document.getElementById('strategy-compare-results');
    const testcasesEl=document.getElementById('testcases-container');
    const evalDetailCard=document.getElementById('eval-detailed-results-card');
    const evalTable=document.getElementById('eval-results-table').querySelector('tbody');
    const statCorrect=document.getElementById('eval-stat-correct');
    const statFaithful=document.getElementById('eval-stat-faithful');
    const statRecall=document.getElementById('eval-stat-recall');
    const statLatency=document.getElementById('eval-stat-latency');

    const evalAddQ=document.getElementById('eval-add-q');
    const evalAddA=document.getElementById('eval-add-a');
    const evalAddSrc=document.getElementById('eval-add-sources');
    const btnAddCase=document.getElementById('btn-add-testcase');

    const docGrid=document.getElementById('doc-grid-container');
    const btnClearDb=document.getElementById('btn-clear-db');

    const modal=document.getElementById('detail-modal');
    const btnCloseModal=document.getElementById('btn-close-modal');
    const modalBody=document.getElementById('modal-body-content');

    // tab routing
    navItems.forEach(item=>{
        item.addEventListener('click', (e)=>{
            e.preventDefault();
            const target=item.getAttribute('data-target');

            navItems.forEach(i=>i.classList.remove('active'));
            item.classList.add('active');

            tabContents.forEach(c=>{
                c.classList.toggle('active', c.id===target);
            });

            currentTab=target;
            if(target==='documents') fetchDocuments();
            else if(target==='evaluator') fetchGoldenDataset();
        });
    });

    // slider display
    sliderDense.addEventListener('input', ()=>{ valDense.textContent=sliderDense.value; });
    sliderSparse.addEventListener('input', ()=>{ valSparse.textContent=sliderSparse.value; });

    // file upload handlers
    dropZone.addEventListener('click', ()=>fileInput.click());

    dropZone.addEventListener('dragover', (e)=>{
        e.preventDefault();
        dropZone.style.borderColor='var(--primary)';
        dropZone.style.background='rgba(139, 92, 246, 0.05)';
    });

    dropZone.addEventListener('dragleave', ()=>{
        dropZone.style.borderColor='rgba(255, 255, 255, 0.1)';
        dropZone.style.background='rgba(255, 255, 255, 0.01)';
    });

    dropZone.addEventListener('drop', (e)=>{
        e.preventDefault();
        dropZone.style.borderColor='rgba(255, 255, 255, 0.1)';
        dropZone.style.background='rgba(255, 255, 255, 0.01)';
        if(e.dataTransfer.files.length>0) handleUpload(e.dataTransfer.files[0]);
    });

    fileInput.addEventListener('change', ()=>{
        if(fileInput.files.length>0) handleUpload(fileInput.files[0]);
    });

    async function handleUpload(file){
        ingestFeedback.className='feedback-msg';
        ingestFeedback.textContent=`Uploading ${file.name}...`;

        const fd=new FormData();
        fd.append('file', file);
        fd.append('strategy', selectStrategy.value);

        try{
            const resp=await fetch(`${API}/v1/ingest`, {method:'POST', body:fd});
            const data=await resp.json();
            if(resp.ok){
                ingestFeedback.className='feedback-msg success';
                ingestFeedback.textContent=`Done! ${data.chunks_added} chunks added, ${data.chunks_skipped} dupes skipped.`;
                fetchDocuments();
            } else {
                ingestFeedback.className='feedback-msg error';
                ingestFeedback.textContent=`Error: ${data.detail||'Upload failed'}`;
            }
        } catch(e){
            ingestFeedback.className='feedback-msg error';
            ingestFeedback.textContent='Connection error';
            console.error(e);
        }
    }

    // query submission
    btnSubmit.addEventListener('click', submitQuery);
    queryInput.addEventListener('keypress', (e)=>{
        if(e.key==='Enter') submitQuery();
    });

    async function submitQuery(){
        const q=queryInput.value.trim();
        if(!q) return;

        loader.classList.remove('hidden');
        queryResults.classList.add('hidden');

        try{
            const resp=await fetch(`${API}/v1/ask`, {
                method:'POST',
                headers:{'Content-Type':'application/json'},
                body:JSON.stringify({
                    query: q,
                    dense_weight: parseFloat(sliderDense.value),
                    sparse_weight: parseFloat(sliderSparse.value),
                    use_reranker: chkReranker.checked
                })
            });

            const data=await resp.json();
            if(resp.ok){
                lastResults=data;
                renderResults(data);
            } else {
                alert(`Error: ${data.detail||'Unknown error'}`);
            }
        } catch(e){
            alert('Failed to connect to server');
            console.error(e);
        } finally {
            loader.classList.add('hidden');
        }
    }

    function setRing(circleId, valId, pct){
        const circle=document.getElementById(circleId);
        const txt=document.getElementById(valId);
        const r=circle.r.baseVal.value;
        const circ=2*Math.PI*r;
        circle.style.strokeDasharray=`${circ} ${circ}`;
        circle.style.strokeDashoffset=circ-(pct/100)*circ;
        txt.textContent=`${Math.round(pct)}%`;
    }

    function renderResults(data){
        queryResults.classList.remove('hidden');

        const s=data.score_details;
        setRing('metric-composite', 'val-composite', s.composite_score*100);
        setRing('metric-faithfulness', 'val-faithfulness', s.groundedness_score*100);
        setRing('metric-relevance', 'val-relevance', s.retrieval_relevance_score*100);
        setRing('metric-completeness', 'val-completeness', s.completeness_score*100);

        // render answer with clickable citation refs
        let raw=data.answer;
        const citMap={};
        data.citations.forEach(c=>{ citMap[c.citation_index]=c; });

        let html=raw.replace(/\n\n/g, '</p><p>').replace(/\n/g, '<br>');
        html=`<p>${html}</p>`;

        html=html.replace(/\[(\d+)\]/g, (match, num)=>{
            const cit=citMap[num];
            const ok=cit ? cit.supported : false;
            const cls=ok ? '' : 'unsupported';
            return `<span class="cit-ref ${cls}" data-cit="${num}" title="${cit ? cit.reason : 'Unverified'}">${num}</span>`;
        });

        answerContent.innerHTML=html;

        // make citations interactive
        answerContent.querySelectorAll('.cit-ref').forEach(ref=>{
            const n=ref.getAttribute('data-cit');
            ref.addEventListener('mouseenter', ()=>highlightChunk(n));
            ref.addEventListener('mouseleave', ()=>clearHighlight());
            ref.addEventListener('click', ()=>{
                switchTab('tab-final');
                highlightChunk(n, true);
            });
        });

        // auditor summary
        if(data.unsupported_claims_count>0){
            auditorSummary.innerHTML=`
                <div class="auditor-alert warning">
                    <i data-lucide="alert-triangle"></i>
                    <div><strong>Warning:</strong> ${data.unsupported_claims_count} unsupported claims detected. Hover red citations for details.</div>
                </div>`;
        } else {
            auditorSummary.innerHTML=`
                <div class="auditor-alert success">
                    <i data-lucide="check-circle-2"></i>
                    <div><strong>All claims verified</strong> — every statement is grounded in retrieved chunks.</div>
                </div>`;
        }
        lucide.createIcons();

        populateInspector(data.retrieval_details, data.citations);
    }

    function switchTab(tabId){
        tabBtns.forEach(b=>b.classList.toggle('active', b.getAttribute('data-tab')===tabId));
        tabPanes.forEach(p=>p.classList.toggle('active', p.id===tabId));
    }

    tabBtns.forEach(btn=>{
        btn.addEventListener('click', ()=>switchTab(btn.getAttribute('data-tab')));
    });

    function highlightChunk(citNum, scroll=false){
        document.querySelectorAll('.inspector-body .chunk-card').forEach(card=>{
            if(card.getAttribute('data-cit-ref')===citNum){
                card.classList.add('highlighted');
                if(scroll) card.scrollIntoView({behavior:'smooth', block:'center'});
            } else {
                card.classList.remove('highlighted');
            }
        });
    }

    function clearHighlight(){
        document.querySelectorAll('.inspector-body .chunk-card').forEach(c=>c.classList.remove('highlighted'));
    }

    function populateInspector(details, verified){
        denseContainer.innerHTML='';
        sparseContainer.innerHTML='';
        fusionContainer.innerHTML='';
        finalContainer.innerHTML='';

        if(!details.dense_results.length){
            denseContainer.innerHTML='<p class="label">No vector results.</p>';
        } else {
            details.dense_results.forEach((ch, i)=>{
                denseContainer.appendChild(makeChunkCard(ch, `Rank ${i+1}`, `Score: ${ch.score.toFixed(3)}`));
            });
        }

        if(!details.sparse_results.length){
            sparseContainer.innerHTML='<p class="label">No keyword matches.</p>';
        } else {
            details.sparse_results.forEach((ch, i)=>{
                sparseContainer.appendChild(makeChunkCard(ch, `Rank ${i+1}`, `BM25: ${ch.raw_bm25_score.toFixed(2)}`));
            });
        }

        if(!details.fused_results.length){
            fusionContainer.innerHTML='<p class="label">No fusion results.</p>';
        } else {
            details.fused_results.forEach((ch, i)=>{
                fusionContainer.appendChild(makeChunkCard(
                    ch,
                    `RRF: ${ch.rrf_score.toFixed(4)}`,
                    `Dense R: ${ch.dense_rank||'N/A'} | Sparse R: ${ch.sparse_rank||'N/A'}`
                ));
            });
        }

        if(!details.final_results.length){
            finalContainer.innerHTML='<p class="label">No reranked chunks.</p>';
        } else {
            details.final_results.forEach((ch, i)=>{
                const citN=i+1;
                const match=verified.find(c=>c.citation_index===citN);

                let badge='';
                if(match){
                    badge=match.supported
                        ? '<span class="status-badge success-badge"><i data-lucide="check-circle" class="w-12"></i> Supported</span>'
                        : '<span class="status-badge error-badge"><i data-lucide="alert-circle" class="w-12"></i> Unsupported</span>';
                }

                const card=makeChunkCard(ch, `Citation [${citN}]`, `Score: ${ch.rerank_score}`, citN);
                const hdr=card.querySelector('.chunk-header');
                const wrap=document.createElement('div');
                wrap.style.display='flex';
                wrap.style.gap='8px';
                wrap.style.alignItems='center';
                wrap.innerHTML=badge;
                hdr.appendChild(wrap);
                finalContainer.appendChild(card);
            });
            lucide.createIcons();
        }
    }

    function makeChunkCard(chunk, badgeTxt, rightTxt, citIdx=null){
        const card=document.createElement('div');
        card.className='chunk-card';
        if(citIdx) card.setAttribute('data-cit-ref', citIdx);

        const meta=chunk.metadata||{};
        const src=meta.source_file||'unknown';
        const heading=meta.section_heading||'General';

        card.innerHTML=`
            <div class="chunk-header">
                <span class="chunk-badge">${badgeTxt}</span>
                <span class="chunk-score">${rightTxt}</span>
            </div>
            <div class="chunk-content">${chunk.content}</div>
            <div class="chunk-footer">
                <span>Source: ${src}</span>
                <span>Section: ${heading}</span>
            </div>`;
        return card;
    }

    // documents tab
    async function fetchDocuments(){
        try{
            const resp=await fetch(`${API}/v1/documents`);
            const data=await resp.json();
            if(resp.ok){
                docList=data.documents;
                renderDocs(data.documents);
            }
        } catch(e){
            console.error('failed to fetch docs:', e);
        }
    }

    function renderDocs(docs){
        docGrid.innerHTML='';
        if(!docs.length){
            docGrid.innerHTML='<p class="label">No documents indexed yet. Upload a file to get started.</p>';
            return;
        }

        docs.forEach(doc=>{
            const card=document.createElement('div');
            card.className='doc-card';
            card.innerHTML=`
                <div class="doc-icon-wrapper"><i data-lucide="file-text"></i></div>
                <div class="doc-details">
                    <h3>${doc}</h3>
                    <span>Indexed in RAG Database</span>
                </div>`;
            docGrid.appendChild(card);
        });
        lucide.createIcons();
    }

    btnClearDb.addEventListener('click', async()=>{
        if(!confirm('Delete all indexes? This cannot be undone.')) return;
        try{
            const resp=await fetch(`${API}/v1/documents`, {method:'DELETE'});
            const data=await resp.json();
            if(resp.ok){
                alert(data.message);
                fetchDocuments();
            }
        } catch(e){
            alert('Failed to clear.');
            console.error(e);
        }
    });

    // evaluation
    async function fetchGoldenDataset(){
        try{
            const resp=await fetch(`${API}/v1/evaluation/golden`);
            const data=await resp.json();
            if(resp.ok){
                goldenData=data;
                renderTestcases(data);
            }
        } catch(e){
            console.error('failed to load test cases:', e);
        }
    }

    function renderTestcases(dataset){
        testcasesEl.innerHTML='';
        if(!dataset.length){
            testcasesEl.innerHTML='<p class="label">No test cases yet.</p>';
            return;
        }

        dataset.forEach(tc=>{
            const card=document.createElement('div');
            card.className='testcase-item';
            card.innerHTML=`
                <div class="testcase-q">Q: ${tc.question}</div>
                <div class="testcase-a">Expected: ${tc.expected_answer}</div>
                <div class="testcase-meta">Sources: ${tc.expected_sources.join(', ')}</div>`;
            testcasesEl.appendChild(card);
        });
    }

    btnAddCase.addEventListener('click', async()=>{
        const q=evalAddQ.value.trim();
        const a=evalAddA.value.trim();
        const srcs=evalAddSrc.value.trim().split(',').map(s=>s.trim()).filter(s=>s);

        if(!q||!a||!srcs.length){
            alert('Fill all fields.');
            return;
        }

        try{
            const resp=await fetch(`${API}/v1/evaluation/add`, {
                method:'POST',
                headers:{'Content-Type':'application/json'},
                body:JSON.stringify({question:q, expected_answer:a, expected_sources:srcs})
            });
            const data=await resp.json();
            if(resp.ok){
                evalAddQ.value='';
                evalAddA.value='';
                evalAddSrc.value='';
                fetchGoldenDataset();
            } else {
                alert(`Error: ${data.detail}`);
            }
        } catch(e){
            alert('Connection failed');
            console.error(e);
        }
    });

    btnRunEval.addEventListener('click', async()=>{
        btnRunEval.disabled=true;
        btnRunEval.querySelector('span').textContent='Evaluating...';

        try{
            const resp=await fetch(`${API}/v1/evaluation`);
            const report=await resp.json();
            if(resp.ok) renderEvalReport(report);
            else alert(`Eval failed: ${report.detail}`);
        } catch(e){
            alert('Evaluation error');
            console.error(e);
        } finally {
            btnRunEval.disabled=false;
            btnRunEval.querySelector('span').textContent='Run Full Evaluation';
        }
    });

    function renderEvalReport(report){
        statCorrect.textContent=`${Math.round(report.average_correctness*100)}%`;
        statFaithful.textContent=`${Math.round(report.average_faithfulness*100)}%`;
        statRecall.textContent=`${Math.round(report.retrieval_recall_rate*100)}%`;
        statLatency.textContent=`${report.average_latency_sec.toFixed(2)}s`;

        evalDetailCard.classList.remove('hidden');
        evalTable.innerHTML='';

        report.results.forEach(r=>{
            const row=document.createElement('tr');
            row.innerHTML=`
                <td>${r.id}</td>
                <td>${r.question}</td>
                <td>${Math.round(r.correctness*100)}%</td>
                <td>${Math.round(r.faithfulness*100)}%</td>
                <td>${r.retrieval_recall===1 ? '<span class="status-badge success-badge">HIT</span>' : '<span class="status-badge error-badge">MISS</span>'}</td>
                <td>${r.latency}s</td>
                <td><button class="btn-secondary btn-mini" data-id="${r.id}">View details</button></td>`;

            row.querySelector('button').addEventListener('click', ()=>showModal(r));
            evalTable.appendChild(row);
        });
        lucide.createIcons();
    }

    function showModal(result){
        modal.classList.remove('hidden');

        let citHtml='';
        if(result.citations && result.citations.length){
            result.citations.forEach(c=>{
                citHtml += `
                    <div style="background:rgba(255,255,255,0.02);padding:10px;border-radius:6px;margin-bottom:8px;border:1px solid var(--border-color)">
                        <strong>Citation [${c.citation_index}]:</strong> "${c.claim}" <br>
                        <span style="color:${c.supported ? 'var(--success)' : 'var(--danger)'};font-size:0.8rem">
                            ${c.supported ? '✓ Supported' : '✗ Unsupported'} - ${c.reason}
                        </span>
                    </div>`;
            });
        } else {
            citHtml='<p class="label">No citations.</p>';
        }

        modalBody.innerHTML=`
            <div style="display:flex;flex-direction:column;gap:15px">
                <div>
                    <strong>Question:</strong>
                    <p style="margin-top:4px;color:var(--text-primary);font-size:0.95rem">${result.question}</p>
                </div>
                <div>
                    <strong>Expected:</strong>
                    <p style="margin-top:4px;color:var(--text-secondary);font-size:0.9rem">${result.expected_answer}</p>
                </div>
                <div>
                    <strong>Generated:</strong>
                    <p style="margin-top:4px;color:#e5e7eb;font-size:0.9rem;background:rgba(0,0,0,0.2);padding:12px;border-radius:6px;border:1px solid var(--border-color)">${result.generated_answer}</p>
                </div>
                <div>
                    <strong>Citation Audit:</strong>
                    <div style="margin-top:8px">${citHtml}</div>
                </div>
            </div>`;
        lucide.createIcons();
    }

    btnCloseModal.addEventListener('click', ()=>modal.classList.add('hidden'));
    window.addEventListener('click', (e)=>{
        if(e.target===modal) modal.classList.add('hidden');
    });

    // strategy comparison
    btnCompare.addEventListener('click', async()=>{
        compareLoader.classList.remove('hidden');
        compareResults.classList.add('hidden');
        btnCompare.disabled=true;

        try{
            const resp=await fetch(`${API}/v1/evaluation/compare`, {
                method:'POST',
                headers:{'Content-Type':'application/x-www-form-urlencoded'},
                body:new URLSearchParams({
                    file_name:'BASWE__15_AI_Engineering_Projects_Guide.docx',
                    strategies:'fixed,structural,semantic'
                })
            });
            const data=await resp.json();
            if(resp.ok) renderComparison(data);
            else alert(`Comparison failed: ${data.detail}`);
        } catch(e){
            alert('Comparison error');
            console.error(e);
        } finally {
            compareLoader.classList.add('hidden');
            btnCompare.disabled=false;
        }
    });

    function renderComparison(results){
        compareResults.classList.remove('hidden');

        let rows='';
        for(const [strat, m] of Object.entries(results)){
            rows += `
                <tr>
                    <td style="font-weight:600;color:#a78bfa">${strat.toUpperCase()}</td>
                    <td>${m.chunks_added}</td>
                    <td>${Math.round(m.average_correctness*100)}%</td>
                    <td>${Math.round(m.average_faithfulness*100)}%</td>
                    <td>${Math.round(m.retrieval_recall_rate*100)}%</td>
                    <td>${m.average_latency_sec.toFixed(2)}s</td>
                </tr>`;
        }

        compareResults.innerHTML=`
            <table class="comparison-table">
                <thead>
                    <tr>
                        <th>Strategy</th><th>Chunks</th><th>Correctness</th>
                        <th>Faithfulness</th><th>Recall</th><th>Latency</th>
                    </tr>
                </thead>
                <tbody>${rows}</tbody>
            </table>`;
    }

    // load initial data
    fetchDocuments();
    fetchGoldenDataset();
});
