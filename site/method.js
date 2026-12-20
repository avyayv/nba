import { renderToString } from "./katex/katex.js";

const eq = ([tex]) => `<div class="formula">${renderToString(tex, { displayMode: true })}</div>`;
const math = (strings) => eq(strings.raw);
const sources = (...files) => `<p class="sources">Code · ${files.map(file =>
  `<a href="https://github.com/avyayv/nba/blob/main/src/nba/${file}.py">${file.split('/').pop()}.py</a>`
).join(' · ')}</p>`;

export function article(fit) {
  return `<article class="method">
  <header><b>NBA.AVYAYV.COM / METHOD</b>
  <h1>How AvPM uses past seasons</h1>
  <p>A guard spends four seasons spotting up in the corner. In year five he runs the offense. Ten games into his new role, we want to estimate how much he contributes to his team’s scoring.</p>
  <p>AvPM gives him a separate rating for each season. A statistical link called a prior lets his first four seasons inform his fifth. That link matters most early in the season, when we’ve seen him run the offense for only a few games.</p></header>
  <section><h2>01 / The AvPM metric</h2>
  <p>Avyay Plus-Minus estimates how much a player will improve his team’s scoring margin over an average player in his next game, in points per 100 possessions. We combine two views of our guard: what happens to lineups he plays in (On/off) and what we expect from his individual stats (Box). Then we put a dollar value on those points.</p>
  <h3>1. Estimate each season separately in one model</h3>
  <p>On/off uses regularized adjusted plus-minus (RAPM). We fit <strong>up to seven seasons together</strong>: the latest season in the data and the six immediately before it. Our guard has played five, so he gets five offensive estimates and five defensive ones. Each possession goes into the column for the season he played it in.</p>
  <p><strong>Measure each lineup.</strong> Split play-by-play into stretches with the same ten players, excluding garbage time. For each offense in stretch <i>i</i>, turn points <i>b</i> on <i>n</i> possessions into points per 100. Twelve points in ten trips gives 120.</p>
  ${math`y_i=100b_i/n_i`}
  <p><strong>Predict the score.</strong> Start with season <i>s</i>’s baseline α. Add a common home advantage <i>H</i> if the offense is home (<i>J</i> = 1, otherwise 0). Add the five attackers’ offensive ratings <i>O</i> and subtract the five defenders’ ratings <i>D</i>. Positive defense means points prevented.</p>
  ${math`\hat y_i=\alpha_s+HJ_i+\sum O_{p,s}-\sum D_{p,s}`}
  <p><strong>Connect the seasons.</strong> For one player on one side of the ball, stack his season ratings into a vector <i>z</i>. The prior describes how similar we expect those ratings to be before seeing the scores. Its covariance matrix, up to scale, has one entry for each pair of seasons <i>s</i> and <i>t</i>:</p>
  ${math`K_{st}=0.5+0.8^{|s-t|}`}
  <p>The 0.5 represents a common career level. The second term lets a departure from that level persist, fading with each year. The year-five row of the matrix has a covariance of 1.30 with year four and 0.91 with year one. Its diagonal entry is 1.50.</p>
  <p><strong>Fit everyone together.</strong> Choose the baselines, home advantage and player ratings that minimize this sum:</p>
  ${math`\sum_i n_i(y_i-\hat y_i)^2+4000\sum_z z^\top K^{-1}z`}
  <p>The first term charges for missed predictions, with twice the weight for twice the possessions. The second uses the inverse of each vector’s covariance matrix to penalize extreme ratings and abrupt jumps. The strength is 4,000. The penalty applies only to player ratings.</p>
  <p>Our guard’s first ten games directly inform his year-five estimate. As he logs more possessions with different teammates, we get more chances to separate his contribution from theirs. If two players always share the floor, that’s still hard.</p>
  <p><strong>Read out one season.</strong> Use the latest snapshot strictly before the rating date. If he’s played in its latest season, take that season’s own fitted ratings. Otherwise, project from his earlier ratings in the window. With <i>k</i> the vector of covariances linking those seasons to the latest one, the projection is:</p>
  ${math`k^\top K^{-1}z`}
  <p>For example, with only last year’s +3 on offense, the projection is 3 × 1.30 / 1.50 = +2.6. We’ll combine this On/off estimate with a separate estimate from his box scores.</p>
  ${sources('algorithms/stints','algorithms/season_rapm','pipeline/history')}

  <h3>2. Calculate rates from opportunities</h3>
  <p>Start with NBA regular-season box scores and play-by-play. For each appearance, record a count <i>a</i> and its exposure <i>e</i>. For minutes, exposure is one game. For shooting, divide makes by attempts. For counts like assists, use the average of offensive and defensive possessions played. Untracked stats get zero exposure.</p>
  ${math`e=\frac{P_{\rm off}+P_{\rm def}}{2}`}
  <p>With 52 possessions on offense and 48 on defense, four assists become 4/50, or 8 per 100. Keep the two possession totals separate too. They’ll matter in step 8.</p>
  <h3>3. Give recent games more weight</h3>
  <p>For each of 16 stats, the first forecast is a fading average. Game <i>g</i> happened <i>d</i> days ago. After one half-life <i>h</i> in days, it counts half as much. The starting rate <i>r</i> carries κ units of exposure, such as attempts for shooting accuracy.</p>
  ${math`F=\frac{\kappa r+\sum_g 2^{-d_g/h}a_g}{\kappa+\sum_g 2^{-d_g/h}e_g}`}
  <p>Suppose the prior is 35% over 20 attempts and the only game was 3 of 6 one half-life ago. The forecast is (7 + 1.5)/(20 + 3) = 37.0%. A small hot streak barely moves the estimate.</p>
  <p>Players first seen more than 30 days after the dataset starts get the pooled rate from newcomers’ first 40 games. Others start with the veteran rate from the stat’s first tracking season.</p>
  ${sources('data/games','algorithms/stats','algorithms/filters')}

  <h3>4. Let uncertainty change how fast we learn</h3>
  <p>The second forecast is a Kalman filter. Start the mean <i>m</i> at the same prior and variance <i>V</i> at τ². Before each game, add variance <i>q</i> per elapsed day Δ and an extra variance <i>u</i> if the team changed (indicator <i>I</i> = 1, otherwise 0).</p>
  ${math`V^-=V+q\Delta+uI`}
  <p>Save the pregame mean first. Then compare it with the observed rate. Observation noise is <i>c</i> divided by exposure, so more opportunities increase the gain <i>G</i>, the fraction of the surprise we keep.</p>
  ${math`G=\frac{V^-}{V^-+c/e}`}
  ${math`m' = m+G(a/e-m),\quad V'=(1-G)V^-`}
  <p>The primed values carry into the next game. With no exposure, skip the update. With a 35% forecast, a 50% result and gain 0.2, the new mean is 38%.</p>
  <h3>5. Pick a forecast for each stat</h3>
  <p><strong>During fitting,</strong> differential evolution tunes the filter parameters separately for each stat. For predictions <i>p</i> made before the games, the error score weights each squared miss by exposure, skipping zeros.</p>
  ${math`\mathrm{MSE}=\frac{\sum_g e_g(p_g-a_g/e_g)^2}{\sum_g e_g}`}
  <p>Four candidates compete on a held-out season: fade alone, Kalman alone, a fitted intercept plus a weighted sum of both, or boosted trees. The trees also see Kalman uncertainty, prior, newcomer status and log-transformed exposure, games and rest. Refit the winner on all post-warmup games.</p>
  <p><strong>At scoring time,</strong> replay the games in order with the saved parameters and winner. Clip negative forecasts to zero and shooting fractions to at most one. Today’s extra row has no outcome to learn from.</p>
  <h3>6. Turn the forecast into basketball features</h3>
  <p>Use 11 rates per 100: two-point, three-point and free-throw attempts, assists, turnovers, both rebound types, steals, blocks, fouls and fouls drawn. Add minutes per game and three shooting values. For each shot type, multiply attempts per 100 (<i>A</i>) by points per make (<i>v</i>) and accuracy above the pooled training rate.</p>
  ${math`vA(p_{\rm player}-p_{\rm league})`}
  <p>At a league rate of 36%, shooting 40% on six threes per 100 possessions adds 3 × 6 × .04 = 0.72 points per 100 before regression. The feature set excludes projected points, the 16th stat.</p>
  ${sources('algorithms/projections','pipeline/avpm','algorithms/avpm')}

  <h3>7. Learn what those box scores are worth</h3>
  <p><strong>Box.</strong> Train on complete player-seasons with at least 300 possessions. The targets are separate adjusted plus-minus fits pooling that season and its immediate neighbors where available, with one baseline and one rating per player per side. Five-fold validation chooses the ridge penalty from 31 log-spaced values from 100 to 100,000.</p>
  <p>For each side, regress those targets <i>T</i> on actual season features standardized by possession-weighted means and standard deviations. With standardized vector <i>f</i>, intercept <i>a</i>, slopes β, possession weights <i>w</i> and mean weight <i>w̄</i>, minimize:</p>
  ${math`\sum w(T-a-f^\top\beta)^2+\bar w\|\beta\|^2`}
  <p>Convert slopes and intercept back to raw units. Score the projected features, then subtract each season’s actual-minutes-weighted mean score on each side. These are the Box ratings. We recompute historical rows using today’s model and each season’s averages.</p>
  ${sources('algorithms/stints','algorithms/rapm','algorithms/season_rapm','pipeline/history')}

  <h3>8. Blend offense and defense separately</h3>
  <p>For each side, take career possessions <i>P</i> before the game. The on/off weight <i>λ</i> reaches 40% at <i>L</i> = 2,500 offensive or 250 defensive possessions. These thresholds were tuned against game margins. Box always keeps at least 20%.</p>
  ${math`\lambda=0.8\frac{P}{P+L}`}
  ${math`R=(1-\lambda)\,\mathrm{Box}+\lambda\,\mathrm{OnOff}`}
  <p>Missing on/off ratings or possession counts default to zero. Add the two side ratings <i>R</i> for AvPM. Take our player at 2,500 possessions on each side, with Box ratings of +1 and 0 and on/off ratings of +3 and +1.65.</p>
  ${math`R_O=0.6(1)+0.4(3)=1.8`}
  ${math`R_D=\tfrac{8}{11}(1.65)=1.2`}
  <p><strong>AvPM = +3.0.</strong> That’s a rate while he plays. To price it, we need to know how often he’s on the court.</p>
  </section>
  <section><h2>02 / Salary calculations</h2>
  <h3>1. Find the contracts we can compare</h3>
  <p>Real Salary comes from Basketball Reference. For the latest game season, keep the highest positive salary per NBA ID recorded by the build date. Match to players who appeared within 365 days and have usable projections. A missing contract shows a dash. Salaries are hidden on historical dates.</p>
  <h3>2. Price minutes above replacement</h3>
  <p>Assume five replacements lose by 10 points per 100 against an average lineup. That makes replacement −2 per player. Let <i>M</i> be projected minutes per game, clipped to 0–48. Use the player’s own minutes forecast directly.</p>
  ${math`x=\max(\mathrm{AvPM}+2,0)\frac{M}{48}`}
  <p>At 28.8 minutes, our player contributes (3 + 2) × 0.6 = 3 points per 100 above replacement across a regulation game. At half the minutes, that drops to 1.5. The salary above the base can fall by more than half.</p>
  ${sources('data/contracts','web/build','algorithms/fair_value')}

  <h3>3. Divide the payroll</h3>
  <p>Require at least 300 matched players and some positive impact. Otherwise there’s no estimate. Set the annual base <i>F</i> to the 10th percentile of matched salaries <i>S</i>. Subtract that base once per match to get the dollars left to share, <i>B</i>.</p>
  ${math`B=\sum_i(S_i-F)`}
  <p>For a curve parameter <i>k</i> in the same units as impact <i>x</i>, calculate a weight <i>W</i>. Near replacement the curve discounts small roles; for large impacts it becomes nearly linear.</p>
  ${math`W_k(x)=\begin{cases}x^2/(x+k)&k>0\\x&k=0\end{cases}`}
  <p>The multiplier <i>C</i> is dollars per unit of weight. Only matched players enter its denominator. Apply the same annual value <i>V</i> formula to everyone, including players without contracts on file.</p>
  ${math`C_k=\frac{B}{\sum_i W_k(x_i)},\quad V_k=F+C_k W_k(x)`}
  <h3>4. Fit the curve by salary rank</h3>
  <p>Sort the <i>N</i> matched estimates and actual salaries independently from low to high. At each rank <i>j</i>, compare natural logs so proportional errors count alike. Search from 0 to 10 for the <i>k</i> minimizing:</p>
  ${math`\frac1N\sum_{j=1}^N\left[\ln\frac{V_{k,(j)}}{S_{(j)}}\right]^2`}
  <p>Keep the linear case if the bounded search fails or improves the loss by at most 10⁻¹². Before rounding, matched estimates add up to matched payroll.</p>
  <h3>5. Read the Surplus tab</h3>
  <p>Imagine 100 players each at impacts 0, 1 and 3. Suppose 100 contracts each pay $2M, $6M and $20M. The base is $2M and $2.2B remains. At <i>k</i> = 1 the weights are 0, 0.5 and 2.25. Their sum is 275, so each unit earns $8M. Those estimates match all three salary ranks. The numerical search returns k ≈ 0.999999, within one dollar of each target.</p>
  <p>Our player has an impact of 3 and earns $6M. His AvPM Salary is $2M + $8M × 2.25 = <strong>$20.0M</strong>. Subtract Real Salary for <strong>+$14.0M surplus</strong>. The site rounds estimates to dollars before subtraction and displays tenths of millions.</p>
  <p>This prices a full season in the projected role. The calculation leaves out missed games, contract limits and future negotiations.</p>
  ${fit?.k != null ? `<p><strong>Latest build:</strong> ${fit.matches} matches · k ≈ ${fit.k.toFixed(3)} · base $${fit.floor.toLocaleString('en-US')} · multiplier $${fit.multiplier.toLocaleString('en-US')}.</p>` : ''}
  ${sources('algorithms/fair_value','web/build')}
  </section></article>`;
}
