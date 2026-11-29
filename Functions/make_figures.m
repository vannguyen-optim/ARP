function make_figures(root,P,out)
% Draw the two Spambase figures from the original fold records and ARP trace.
% To redraw a saved run: make_figures(pwd,[],absoluteRunFolder)
if nargin<3, out=fullfile(root,'results'); end
if nargin<2 || isempty(P)
    P=readtable(fullfile(out,'Spambase_folds.csv'),'TextType','string');
end
methods=["ARP","SmoothSQP","L1SVM"];
labels=["ARP","Smooth SQP","L1-SVM"];
colors=["#083B72","#80398F","#BA3434"];
styles=["-","--","-."];
markers=["o","s","^"];
faces=[colors(1),"none","none"];

[fig,ax]=journal_axes([0.15 0.16 0.81 0.78]);
cleanup=onCleanup(@() close(fig));
maxMiss=0;
for j=1:numel(methods)
    t=P(string(P.Method)==methods(j),:);
    settings=unique(t.Setting);
    pair=zeros(numel(settings),2);
    for k=1:numel(settings)
        rows=t.Setting==settings(k);
        pair(k,:)=[mean(t.Error2(rows)),mean(t.Error1(rows))];
    end
    plot(ax,pair(:,1),pair(:,2),'LineStyle',styles(j),'Color',colors(j), ...
        'LineWidth',1.65,'Marker',markers(j),'MarkerSize',5.5, ...
        'MarkerFaceColor',faces(j),'MarkerEdgeColor',colors(j),'DisplayName',labels(j));
    maxMiss=max(maxMiss,max(pair(:,2)));
end
xlim(ax,[0 1]); xticks(ax,0:.2:1);
ymax=min(1,max(.1,ceil(10*(maxMiss+.01))/10));
ylim(ax,[0 ymax]);
if ymax<=.5, yticks(ax,0:.1:ymax); else, yticks(ax,0:.2:ymax); end
xlabel(ax,'Legitimate email blocked (proportion)','FontSize',14,'Color','black');
ylabel(ax,'Spam missed (proportion)','FontSize',14,'Color','black');
journal_legend(ax);
export_pair(fig,out,'spam_tradeoff');
clear cleanup

trace=readmatrix(fullfile(out,'Spambase_f1_r0.5_trace.csv'));
steps=trace(:,1);
norms=trace(:,4:5);
assert(all(isfinite(norms),'all') && all(norms>=0,'all'),'Invalid slack trace.');
omitZeros=any(norms==0,'all');
norms(norms==0)=NaN;  % Zero has no finite ordinate on a logarithmic axis.
[fig,ax]=journal_axes([0.15 0.215 0.81 0.725]);
cleanup=onCleanup(@() close(fig));
ax.YScale='log';
labels=["Excess slack","Upper bound on excess slack"];
for j=1:2
    plot(ax,steps,norms(:,j),'LineStyle',styles(j),'Color',colors(j), ...
        'LineWidth',1.65,'Marker',markers(j),'MarkerSize',5.5, ...
        'MarkerFaceColor',faces(j),'MarkerEdgeColor',colors(j),'DisplayName',labels(j));
end
positive=norms(isfinite(norms));
if ~isempty(positive)
    lo=floor(log10(min(positive))); hi=max(lo+1,ceil(log10(max(positive))));
    ylim(ax,10.^[lo hi]);
    yticks(ax,10.^(lo:max(1,ceil((hi-lo)/5)):hi));
end
span=max(1,steps(end)-steps(1));
xlim(ax,[steps(1)-.025*span,steps(end)+.025*span]);
xticks(ax,steps(1):max(1,ceil(span/6)):steps(end));
xlabel(ax,'Accepted ARP steps','FontSize',14,'Color','black');
ylabel(ax,'Euclidean norm','FontSize',14,'Color','black');
journal_legend(ax);
if omitZeros
    annotation(fig,'textbox',[.15 .003 .81 .055], ...
        'String','Zero values are omitted on the log scale.','Color','black', ...
        'FontName','Times New Roman','FontSize',10,'Interpreter','none', ...
        'HorizontalAlignment','center','VerticalAlignment','middle', ...
        'Margin',0,'EdgeColor','none');
end
export_pair(fig,out,'spam_slack');
end

function [fig,ax]=journal_axes(position)
fig=figure('Visible','off','Units','inches','Position',[1 1 6.6 4.6], ...
    'Color','white','MenuBar','none','ToolBar','none');
ax=axes(fig,'Units','normalized','Position',position,'Color','white', ...
    'FontName','Times New Roman','FontSize',12,'FontWeight','normal', ...
    'XColor','black','YColor','black','LineWidth',1,'Box','on','TickDir','in', ...
    'XGrid','on','YGrid','on','XMinorGrid','off','YMinorGrid','off', ...
    'GridLineStyle',':','GridColor',[.74 .74 .74],'GridAlpha',1,'Layer','bottom');
hold(ax,'on');
end

function journal_legend(ax)
legend(ax,'Location','northeast','Box','on','Color','white', ...
    'TextColor','black','EdgeColor',[.35 .35 .35],'FontName','Times New Roman', ...
    'FontSize',11,'Interpreter','none');
end

function export_pair(fig,out,name)
sizeOptions={'Units','inches','Width',6.6,'Height',4.6,'Padding','figure', ...
    'BackgroundColor','white'};
exportgraphics(fig,fullfile(out,[name '.pdf']),'ContentType','vector',sizeOptions{:});
exportgraphics(fig,fullfile(out,[name '.png']),'Resolution',600,sizeOptions{:});
end
