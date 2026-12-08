/* Pure URL classification. No page DOM, scripting, cookies or account access. */
function publicPage(raw) {
  const url = new URL(raw);
  if (!["https:", "http:"].includes(url.protocol) || url.username || url.password ||
      url.port || url.search || url.hash ||
      !["basic.10jqka.com.cn", "stockpage.10jqka.com.cn"].includes(url.hostname)) {
    throw new Error("只支持不带参数的同花顺公开个股首页。");
  }
  const match = url.pathname.match(/^\/(00[0-3]\d{3}|30[01]\d{3}|60\d{4}|68[89]\d{3}|[489]\d{5})\/(?:index\.html)?$/);
  if (!match) throw new Error("当前页不在公开个股首页白名单。");
  return {code: match[1], url: `${url.protocol}//${url.hostname}/${match[1]}/`};
}
if (typeof module !== "undefined") module.exports = {publicPage};
